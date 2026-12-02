// see_route.c — POST /v1/see for llb-serve: image in, COCO-80 detections out (D-FINE-N).
// #include'd by serve.c before route(); uses serve.c's Conn / json_reply / sb / jv / pipe_cloexec.
#define SEE_RESP_MAX (1 << 20)

typedef struct {
    const char *script, *python, *model, *labels, *ep;
    int threads, timeout_ms;
    long max_image_bytes;
} SeeCfg;

typedef struct { int in_fd, out_fd; pid_t pid; long next_id; } SeeWorker;

static SeeCfg see_cfg;
static int see_cfg_done;
static SeeWorker see_w = {-1, -1, 0, 0};
static pthread_mutex_t see_lock = PTHREAD_MUTEX_INITIALIZER;

static const char *see_env(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}

static void see_cfg_init(void) {
    if (see_cfg_done) return;
    see_cfg.script = see_env("LLB_SEE_SCRIPT", "");
    see_cfg.python = see_env("LLB_SEE_PYTHON", "python3");
    see_cfg.model = see_env("LLB_SEE_MODEL", "");
    see_cfg.labels = see_env("LLB_SEE_LABELS", "");
    see_cfg.ep = see_env("LLB_SEE_EP", "auto");
    see_cfg.threads = atoi(see_env("LLB_SEE_THREADS", "4"));
    see_cfg.timeout_ms = atoi(see_env("LLB_SEE_TIMEOUT_MS", "30000"));
    see_cfg.max_image_bytes = atol(see_env("LLB_SEE_MAX_IMAGE_BYTES", "4194304"));
    if (see_cfg.threads < 1) see_cfg.threads = 1;
    if (see_cfg.timeout_ms < 1000) see_cfg.timeout_ms = 1000;
    if (see_cfg.max_image_bytes < 1024) see_cfg.max_image_bytes = 1024;
    see_cfg_done = 1;
    if (*see_cfg.script)
        logf_("see: /v1/see on: %s %s --model %s --ep %s", see_cfg.python, see_cfg.script,
              *see_cfg.model ? see_cfg.model : "(LLB_SEE_MODEL unset)", see_cfg.ep);
}

static char *see_err(int code, const char *msg) {
    sb e = {0};
    err_json(&e, code, code >= 500 ? "unavailable_error" : "invalid_request_error", msg);
    return e.p;
}

static int route_b64_ok(const char *s, size_t n) {
    if (n == 0 || n % 4) return 0;
    size_t pad = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/';
        if (c == '=') {
            if (i < n - 2 || pad == 2) return 0;
            pad++;
        } else if (!ok || pad) return 0;
    }
    return 1;
}

static void see_worker_stop(void) {
    if (see_w.out_fd >= 0) { close(see_w.out_fd); see_w.out_fd = -1; }
    if (see_w.in_fd >= 0) { close(see_w.in_fd); see_w.in_fd = -1; }
    if (see_w.pid > 0) {
        kill(see_w.pid, SIGTERM);
        waitpid(see_w.pid, NULL, 0);
        see_w.pid = 0;
    }
}

static int see_worker_start(char *err, size_t errlen) {
    see_worker_stop();
    if (!*see_cfg.model) return snprintf(err, errlen, "vision is not configured (set LLB_SEE_MODEL)"), -1;
    int pin[2], pout[2];
    if (pipe_cloexec(pin) || pipe_cloexec(pout))
        return snprintf(err, errlen, "cannot create detector pipes: %s", strerror(errno)), -1;
    char tbuf[16], mbuf[32];
    snprintf(tbuf, sizeof tbuf, "%d", see_cfg.threads);
    snprintf(mbuf, sizeof mbuf, "%ld", see_cfg.max_image_bytes);
    pid_t pid = fork();
    if (pid < 0) {
        snprintf(err, errlen, "cannot fork detector: %s", strerror(errno));
        close(pin[0]), close(pin[1]), close(pout[0]), close(pout[1]);
        return -1;
    }
    if (pid == 0) {
        dup2(pin[0], 0);
        dup2(pout[1], 1);
        close_extra_fds();
        if (*see_cfg.labels)
            execlp(see_cfg.python, see_cfg.python, "-u", see_cfg.script, "--model", see_cfg.model, "--labels",
                   see_cfg.labels, "--ep", see_cfg.ep, "--threads", tbuf, "--max-image-bytes", mbuf, (char *)NULL);
        else
            execlp(see_cfg.python, see_cfg.python, "-u", see_cfg.script, "--model", see_cfg.model, "--ep", see_cfg.ep,
                   "--threads", tbuf, "--max-image-bytes", mbuf, (char *)NULL);
        _exit(127);
    }
    close(pin[0]), close(pout[1]);
    see_w.in_fd = pin[1], see_w.out_fd = pout[0], see_w.pid = pid;
    logf_("see: detector pid=%d", (int)pid);
    return 0;
}

static int see_read_line(int fd, char *buf, size_t cap, int timeout_ms) {
    size_t n = 0;
    double end = now() + timeout_ms / 1000.0;
    for (;;) {
        double left = end - now();
        if (left <= 0) return -2;
        struct pollfd pf = {.fd = fd, .events = POLLIN};
        int pr = poll(&pf, 1, (int)(left * 1000) + 1);
        if (pr < 0) { if (errno == EINTR) continue; return -1; }
        if (pr == 0) return -2;
        ssize_t r = read(fd, buf + n, cap - 1 - n);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        n += (size_t)r;
        if (memchr(buf, '\n', n)) {
            buf[n] = 0;
            char *nl = strchr(buf, '\n');
            if (nl) *nl = 0;
            return 0;
        }
        if (n >= cap - 1) return -3;
    }
}

static char *see_process(const char *body_s, int *status) {
    see_cfg_init();
    *status = 200;
    if (!*see_cfg.script) return *status = 503, see_err(503, "vision is not enabled on this backend");
    const char *perr = NULL;
    jv *body = json_parse(body_s, &perr);
    if (!body || body->type != J_OBJ) return json_free(body), *status = 400, see_err(400, perr ? perr : "body must be a JSON object");
    const jv *img = json_get(body, "image") ? json_get(body, "image") : json_get(body, "image_b64");
    const jv *task = json_get(body, "task"), *thr = json_get(body, "threshold"), *md = json_get(body, "max_detections");
    char msg[256];
    int code = 0;
    double threshold = thr && thr->type == J_NUM ? thr->num : 0.4;
    long max_det = md && md->type == J_NUM ? (long)md->num : 100;
    if (task && task->type != J_STR) code = 400, snprintf(msg, sizeof msg, "task must be a string");
    else if (task && task->type == J_STR && strcmp(task->str, "detect") && strcmp(task->str, "describe"))
        code = 400, snprintf(msg, sizeof msg, "task must be detect or describe");
    else if (task && task->type == J_STR && !strcmp(task->str, "describe"))
        return json_free(body), *status = 503, see_err(503, "vision describe is not enabled on this backend (detect-only build)");
    else if (!img || img->type != J_STR || !img->str[0]) code = 400, snprintf(msg, sizeof msg, "image must be a base64 string or data URL");
    else if (thr && (thr->type != J_NUM || thr->num < 0.0 || thr->num > 1.0)) code = 400, snprintf(msg, sizeof msg, "threshold must be a number in [0,1]");
    else if (md && (md->type != J_NUM || md->num < 1 || md->num > 300 || md->num != (long)md->num))
        code = 400, snprintf(msg, sizeof msg, "max_detections must be an integer in [1,300]");
    if (code) return json_free(body), *status = code, see_err(code, msg);

    const char *b64 = img->str;
    if (!strncmp(b64, "data:", 5)) {
        const char *comma = strchr(b64, ',');
        if (!comma || !strstr(b64, ";base64")) return json_free(body), *status = 400, see_err(400, "image must be a base64 data URL");
        b64 = comma + 1;
    }
    size_t blen = strlen(b64);
    if (blen > (size_t)((see_cfg.max_image_bytes + 2) / 3 * 4 + 8)) return json_free(body), *status = 413, see_err(413, "image is too large");
    if (!route_b64_ok(b64, blen)) return json_free(body), *status = 400, see_err(400, "image is not valid base64");

    pthread_mutex_lock(&see_lock);
    char lerr[256] = {0};
    if (see_w.pid <= 0 && see_worker_start(lerr, sizeof lerr)) {
        pthread_mutex_unlock(&see_lock);
        return json_free(body), *status = 503, see_err(503, lerr[0] ? lerr : "detector did not start");
    }
    long id = ++see_w.next_id;
    sb req = {0};
    sb_fmt(&req, "{\"id\":%ld,\"image_b64\":\"", id);
    sb_add(&req, b64);
    sb_fmt(&req, "\",\"threshold\":%.6g,\"max_detections\":%ld,\"task\":\"detect\"}\n", threshold, max_det);
    json_free(body);

    size_t off = 0;
    while (off < req.n) {
        ssize_t w = write(see_w.in_fd, req.p + off, req.n - off);
        if (w > 0) { off += (size_t)w; continue; }
        if (w < 0 && errno == EINTR) continue;
        break;
    }
    int wrote = off == req.n;
    free(req.p);
    if (!wrote) { see_worker_stop(); pthread_mutex_unlock(&see_lock); return *status = 503, see_err(503, "detector is not running"); }

    char *line = malloc(SEE_RESP_MAX);
    if (!line) { pthread_mutex_unlock(&see_lock); return *status = 500, see_err(500, "out of memory"); }
    int r = see_read_line(see_w.out_fd, line, SEE_RESP_MAX, see_cfg.timeout_ms);
    if (r != 0) {
        see_worker_stop();
        pthread_mutex_unlock(&see_lock);
        free(line);
        return *status = 503, see_err(503, r == -2 ? "detector timed out" : r == -3 ? "detector reply too large" : "detector is not running");
    }
    pthread_mutex_unlock(&see_lock);

    char *sp = strchr(line, ' ');
    if (!sp || strtol(line, NULL, 10) != id) return free(line), *status = 503, see_err(503, "detector protocol desync");
    const char *rbody = sp + 1, *e2 = NULL;
    jv *resp = json_parse(rbody, &e2);
    if (!resp || resp->type != J_OBJ) return free(line), json_free(resp), *status = 500, see_err(500, "detector produced invalid JSON");
    const jv *er = json_get(resp, "error");
    if (er && er->type == J_OBJ) {
        const jv *ec = json_get(er, "code");
        *status = ec && ec->type == J_NUM ? (int)ec->num : 500;
    }
    json_free(resp);
    char *out = strdup(rbody);
    free(line);
    return out;
}

static void handle_see(Conn *c, const char *body_s) {
    int status = 200;
    char *out = see_process(body_s, &status);
    if (!out) out = see_err(500, "detector failed");
    json_reply(c, status, out);
    free(out);
}

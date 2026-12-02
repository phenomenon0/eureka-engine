// hear_route.c — POST /v1/hear for llb-serve: WAV in, transcript out via whisper-server sidecar.
// #include'd by serve.c before route(); supports both external LLB_HEAR_URL and --whisper spawn.
#define HEAR_RESP_MAX (4 << 20)

typedef struct {
    const char *url, *host, *path, *model_id, *model_path, *model_sha, *engine;
    int port, timeout_ms;
    long max_audio_bytes;
} HearCfg;

static HearCfg hear_cfg;
static int hear_cfg_done;
static pthread_mutex_t hear_lock = PTHREAD_MUTEX_INITIALIZER;
static const char *whisper_bin, *whisper_model, *hear_model_override;
static int whisper_port = 8137;
static pid_t whisper_pid = -1;

static const char *hear_env(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}

static int hear_parse_url(const char *url, char *h, size_t hcap, int *port_o, char *path, size_t pcap) {
    if (strncmp(url, "http://", 7)) return -1;
    const char *p = url + 7, *slash = strchr(p, '/'), *colon = strchr(p, ':');
    size_t hlen = (colon && (!slash || colon < slash)) ? (size_t)(colon - p) : (slash ? (size_t)(slash - p) : strlen(p));
    *port_o = (colon && (!slash || colon < slash)) ? atoi(colon + 1) : 80;
    if (!hlen || hlen >= hcap || *port_o <= 0 || *port_o >= 65536) return -1;
    memcpy(h, p, hlen), h[hlen] = 0;
    snprintf(path, pcap, "%s", slash ? slash : "/inference");
    return 0;
}

static void hear_cfg_init(void) {
    if (hear_cfg_done) return;
    static char hbuf[256], pbuf[512], auto_url[128];
    if (whisper_bin && whisper_model && !*hear_env("LLB_HEAR_URL", "")) {
        snprintf(auto_url, sizeof auto_url, "http://127.0.0.1:%d/inference", whisper_port);
        hear_cfg.url = auto_url;
    } else hear_cfg.url = hear_env("LLB_HEAR_URL", "");
    hear_cfg.model_id = hear_model_override ? hear_model_override : hear_env("LLB_HEAR_MODEL_ID", "whisper-base.en-q5_1");
    hear_cfg.model_path = whisper_model ? whisper_model : hear_env("LLB_HEAR_MODEL_PATH", "");
    hear_cfg.model_sha = hear_env("LLB_HEAR_MODEL_SHA256", "");
    hear_cfg.engine = hear_env("LLB_HEAR_ENGINE", "whisper.cpp");
    hear_cfg.timeout_ms = atoi(hear_env("LLB_HEAR_TIMEOUT_MS", "30000"));
    hear_cfg.max_audio_bytes = atol(hear_env("LLB_HEAR_MAX_AUDIO_BYTES", "16777216"));
    if (hear_cfg.timeout_ms < 1000) hear_cfg.timeout_ms = 1000;
    if (hear_cfg.max_audio_bytes < 1024) hear_cfg.max_audio_bytes = 1024;
    hear_cfg.host = hbuf, hear_cfg.path = pbuf;
    if (*hear_cfg.url && hear_parse_url(hear_cfg.url, hbuf, sizeof hbuf, &hear_cfg.port, pbuf, sizeof pbuf)) {
        logf_("hear: LLB_HEAR_URL is not http://HOST:PORT/PATH — /v1/hear disabled");
        hear_cfg.url = "";
    }
    hear_cfg_done = 1;
    if (*hear_cfg.url) logf_("hear: /v1/hear on: whisper-server at %s:%d%s", hbuf, hear_cfg.port, pbuf);
}

static int hear_connect(const char *h, int p, int timeout_ms, char *err, size_t errlen) {
    struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM}, *res = NULL;
    char ps[16];
    snprintf(ps, sizeof ps, "%d", p);
    int g = getaddrinfo(h, ps, &hints, &res);
    if (g) return snprintf(err, errlen, "resolve %s: %s", h, gai_strerror(g)), -1;
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) return snprintf(err, errlen, "socket: %s", strerror(errno)), freeaddrinfo(res), -1;
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    struct timeval tv = {timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (connect(fd, res->ai_addr, res->ai_addrlen)) {
        snprintf(err, errlen, "connect %s:%d: %s", h, p, strerror(errno));
        close(fd), freeaddrinfo(res);
        return -1;
    }
    freeaddrinfo(res);
    return fd;
}

static void whisper_start(void) {
    if (!whisper_bin) return;
    if (!whisper_model) { logf_("hear: --whisper-model is required with --whisper; /v1/hear will 503"); return; }
    pid_t p = fork();
    if (p < 0) { logf_("hear: fork failed: %s", strerror(errno)); return; }
    if (!p) {
        char ps[16];
        snprintf(ps, sizeof ps, "%d", whisper_port);
        close_extra_fds();
        execl(whisper_bin, whisper_bin, "--host", "127.0.0.1", "--port", ps, "-m", whisper_model, "-t", "8", (char *)NULL);
        _exit(127);
    }
    whisper_pid = p;
    char e[64];
    for (int i = 0; i < 300; i++) {
        int fd = hear_connect("127.0.0.1", whisper_port, 200, e, sizeof e), st;
        if (fd >= 0) { close(fd); if (waitpid(p, &st, WNOHANG) == p) whisper_pid = -1; break; }
        if (waitpid(p, &st, WNOHANG) == p) { whisper_pid = -1; break; }
        usleep(100000);
    }
    if (whisper_pid > 0) hear_cfg_init();
}

static char *hear_err(int code, const char *msg) {
    sb e = {0};
    err_json(&e, code, code >= 500 ? "unavailable_error" : "invalid_request_error", msg);
    return e.p;
}

static int hear_b64_dec(const char *s, size_t n, unsigned char *out, size_t cap, size_t *outn) {
    size_t o = 0;
    unsigned acc = 0;
    int bits = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        int v = (c >= 'A' && c <= 'Z') ? c - 'A' : (c >= 'a' && c <= 'z') ? c - 'a' + 26
              : (c >= '0' && c <= '9') ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (v < 0) { if (c == '=') break; return -1; }
        acc = (acc << 6) | (unsigned)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o >= cap) return -1;
            out[o++] = (unsigned char)((acc >> bits) & 0xFF);
        }
    }
    return *outn = o, 0;
}

static double hear_wav_seconds(const unsigned char *p, size_t n) {
    if (n < 44 || memcmp(p, "RIFF", 4) || memcmp(p + 8, "WAVE", 4)) return 0.0;
    unsigned ch = 0, bits = 0, rate = 0;
    unsigned long long data = 0;
    for (size_t pos = 12; pos + 8 <= n;) {
        unsigned long sz = (unsigned long)p[pos + 4] | ((unsigned long)p[pos + 5] << 8) |
                           ((unsigned long)p[pos + 6] << 16) | ((unsigned long)p[pos + 7] << 24);
        if (!memcmp(p + pos, "fmt ", 4) && pos + 24 <= n) {
            ch = (unsigned)p[pos + 10] | ((unsigned)p[pos + 11] << 8);
            rate = (unsigned)p[pos + 12] | ((unsigned)p[pos + 13] << 8) | ((unsigned)p[pos + 14] << 16) | ((unsigned)p[pos + 15] << 24);
            bits = (unsigned)p[pos + 22] | ((unsigned)p[pos + 23] << 8);
        } else if (!memcmp(p + pos, "data", 4)) { data = sz; break; }
        pos += 8 + sz + (sz & 1);
    }
    unsigned long long bps = (unsigned long long)ch * rate * (bits / 8);
    return (bps && data) ? (double)data / (double)bps : 0.0;
}

static char *hear_http_body(char *raw, size_t rawlen, int *status) {
    char *hdr_end = strstr(raw, "\r\n\r\n");
    if (!hdr_end || sscanf(raw, "HTTP/%*d.%*d %d", status) != 1) return NULL;
    char *body = hdr_end + 4, *h = strcasestr(raw, "\r\ntransfer-encoding:");
    size_t blen = rawlen - (size_t)(body - raw);
    if (!(h && h < hdr_end && strcasestr(h, "chunked") && strcasestr(h, "chunked") < hdr_end)) return strndup(body, blen);
    sb out = {0};
    for (size_t pos = 0; pos < blen;) {
        char *end = NULL;
        long sz = strtol(body + pos, &end, 16);
        if (end == body + pos || sz <= 0) break;
        while (end < body + blen && *end != '\n') end++;
        if (end >= body + blen) break;
        pos = (size_t)(end - body) + 1;
        if (pos + (size_t)sz > blen) break;
        sb_addn(&out, body + pos, (size_t)sz);
        pos += (size_t)sz;
        while (pos + 1 < blen && body[pos] == '\r' && body[pos + 1] == '\n') pos += 2;
    }
    return out.p;
}

static char *hear_process(const char *body_s, int *status) {
    hear_cfg_init();
    *status = 200;
    if (!*hear_cfg.url || (whisper_bin && whisper_pid <= 0))
        return *status = 503, hear_err(503, "hearing is not enabled on this backend");
    const char *perr = NULL;
    jv *body = json_parse(body_s, &perr);
    if (!body || body->type != J_OBJ) return json_free(body), *status = 400, hear_err(400, perr ? perr : "body must be a JSON object");
    const jv *au = json_get(body, "audio") ? json_get(body, "audio") : json_get(body, "audio_b64");
    const jv *task = json_get(body, "task"), *lang = json_get(body, "language"), *model = json_get(body, "model");
    if (task && task->type == J_STR && strcmp(task->str, "transcribe"))
        return json_free(body), *status = 503, hear_err(503, "hearing translate is not enabled on this backend (transcribe-only build)");
    if ((task && task->type != J_STR) || !au || au->type != J_STR || !au->str[0] ||
        (lang && lang->type != J_STR) || (model && model->type != J_STR)) {
        const char *m = (task && task->type != J_STR) ? "task must be a string"
                      : (!au || au->type != J_STR || !au->str[0]) ? "audio must be a base64 WAV string or data URL"
                      : (lang && lang->type != J_STR) ? "language must be a string" : "model must be a string";
        return json_free(body), *status = 400, hear_err(400, m);
    }
    const char *b64 = au->str;
    if (!strncmp(b64, "data:", 5)) {
        const char *comma = strchr(b64, ',');
        if (!comma || !strstr(b64, ";base64")) return json_free(body), *status = 400, hear_err(400, "audio must be a base64 data URL");
        b64 = comma + 1;
    }
    size_t blen = strlen(b64), dcap = blen / 4 * 3 + 4, wavn = 0;
    if (blen > (size_t)((hear_cfg.max_audio_bytes + 2) / 3 * 4 + 8)) return json_free(body), *status = 413, hear_err(413, "audio is too large");
    if (!route_b64_ok(b64, blen)) return json_free(body), *status = 400, hear_err(400, "audio is not valid base64");
    unsigned char *wav = malloc(dcap);
    if (!wav) return json_free(body), *status = 500, hear_err(500, "out of memory");
    if (hear_b64_dec(b64, blen, wav, dcap, &wavn) || wavn < 12) return free(wav), json_free(body), *status = 400, hear_err(400, "audio is not valid base64");
    double secs = hear_wav_seconds(wav, wavn);
    if (secs <= 0.0) return free(wav), json_free(body), *status = 400, hear_err(400, "audio must be a RIFF/WAVE file with a readable data chunk");

    pthread_mutex_lock(&hear_lock);
    char uerr[256] = {0}, *ubody = NULL;
    int ust = 0;
    double t0 = now(), ums = 0;
    int fd = hear_connect(hear_cfg.host, hear_cfg.port, hear_cfg.timeout_ms, uerr, sizeof uerr);
    if (fd >= 0) {
        static const char *bnd = "----llbhear7f3c9a1d";
        sb pre = {0}, suf = {0}, head = {0};
        sb_fmt(&pre, "--%s\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n"
                     "--%s\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0\r\n"
                     "--%s\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n%s\r\n"
                     "--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
                     "Content-Type: audio/wav\r\n\r\n", bnd, bnd, bnd, (lang && lang->type == J_STR) ? lang->str : "en", bnd);
        sb_fmt(&suf, "\r\n--%s--\r\n", bnd);
        sb_fmt(&head, "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: multipart/form-data; boundary=%s\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n", hear_cfg.path, hear_cfg.host, hear_cfg.port, bnd, pre.n + wavn + suf.n);
        int bad = send_all(fd, head.p, head.n) || send_all(fd, pre.p, pre.n) || send_all(fd, (const char *)wav, wavn) || send_all(fd, suf.p, suf.n);
        free(pre.p), free(suf.p), free(head.p);
        if (!bad) {
            char *raw = malloc(HEAR_RESP_MAX);
            size_t rn = 0;
            int rbad = 0;
            while (raw) {
                if (rn + 4096 > HEAR_RESP_MAX) { rbad = -2; break; }
                ssize_t r = read(fd, raw + rn, HEAR_RESP_MAX - rn - 1);
                if (r > 0) { rn += (size_t)r; continue; }
                if (r == 0) break;
                if (errno == EINTR) continue;
                rbad = -1; break;
            }
            if (raw && !rbad) raw[rn] = 0, ums = (now() - t0) * 1000.0, ubody = hear_http_body(raw, rn, &ust);
            else snprintf(uerr, sizeof uerr, rbad == -2 ? "whisper-server reply too large" : "whisper-server read failed/timed out");
            free(raw);
        } else snprintf(uerr, sizeof uerr, "write to whisper-server failed: %s", strerror(errno));
        close(fd);
    }
    pthread_mutex_unlock(&hear_lock);
    free(wav);

    if (!ubody || ust != 200) {
        char m[512];
        snprintf(m, sizeof m, "%s (upstream %d)", uerr[0] ? uerr : "whisper-server returned an error", ust);
        return free(ubody), json_free(body), *status = 503, hear_err(503, m);
    }
    const char *e2 = NULL;
    jv *resp = json_parse(ubody, &e2);
    free(ubody);
    const jv *text = resp && resp->type == J_OBJ ? json_get(resp, "text") : NULL;
    if (!text || text->type != J_STR) {
        const char *why = !resp || resp->type != J_OBJ ? "whisper-server produced invalid JSON" : "whisper-server reply had no text";
        return json_free(resp), json_free(body), *status = 503, hear_err(503, why);
    }
    char *t = text->str;
    while (*t == ' ') t++;
    size_t tl = strlen(t);
    while (tl && (t[tl - 1] == ' ' || t[tl - 1] == '\n' || t[tl - 1] == '\r')) t[--tl] = 0;
    sb o = {0};
    sb_add(&o, "{\"model\":");
    json_quote(&o, (model && model->type == J_STR) ? model->str : hear_cfg.model_id);
    sb_add(&o, ",\"task\":\"transcribe\",\"text\":");
    json_quote(&o, t);
    sb_add(&o, ",\"language\":");
    json_quote(&o, (lang && lang->type == J_STR) ? lang->str : "en");
    sb_fmt(&o, ",\"audio_seconds\":%.4f,\"usage\":{\"audio_seconds\":%.4f},\"llb\":{\"engine\":", secs, secs);
    json_quote(&o, hear_cfg.engine);
    sb_fmt(&o, ",\"route\":\"/v1/hear\",\"ms\":%.2f,\"rtf\":%.6f,\"audio_bytes\":%zu,\"model_path\":", ums, secs > 0 ? (ums / 1000.0) / secs : 0.0, wavn);
    json_quote(&o, hear_cfg.model_path);
    sb_add(&o, ",\"model_sha256\":");
    json_quote(&o, hear_cfg.model_sha);
    sb_fmt(&o, ",\"upstream\":\"%s:%d%s\"}}", hear_cfg.host, hear_cfg.port, hear_cfg.path);
    json_free(resp), json_free(body);
    return o.p;
}

static void handle_hear(Conn *c, const char *body_s) {
    int status = 200;
    char *out = hear_process(body_s, &status);
    if (!out) out = hear_err(500, "hearing failed");
    json_reply(c, status, out);
    free(out);
}

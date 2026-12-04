/*
 * eureka-tray — Native Linux System Tray & Popover Shell for Eureka Engine
 *
 * Ultra-light native C11 + GTK3 + libcurl tray daemon (~60 KB binary).
 * Connects to `eureka serve` on http://127.0.0.1:9932/v1/eureka/, auto-starts
 * the daemon if needed, exposes installed & recommended models, Creative Studio
 * quick-launch, and 1-click VRAM unload.
 *
 * Supports `--check` for headless verification without an X11/Wayland display.
 */

#define _POSIX_C_SOURCE 200809L
#include <curl/curl.h>
#include <gtk/gtk.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char *data;
    size_t len;
} MemBuf;

static char g_base_url[256] = "http://127.0.0.1:9932";
static pid_t g_daemon_pid = -1;
static GtkWidget *g_menu = NULL;

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t n = size * nmemb;
    MemBuf *b = (MemBuf *)userdata;
    char *next = realloc(b->data, b->len + n + 1);
    if (!next) return 0;
    b->data = next;
    memcpy(b->data + b->len, ptr, n);
    b->len += n;
    b->data[b->len] = '\0';
    return n;
}

static char *http_call(const char *method, const char *path, const char *json_body, long *out_code) {
    CURL *curl = curl_easy_init();
    if (!curl) return NULL;
    char url[512];
    snprintf(url, sizeof(url), "%s%s", g_base_url, path);

    MemBuf buf = { calloc(1, 1), 0 };
    struct curl_slist *hdrs = NULL;
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &buf);
    if (strcmp(method, "POST") == 0) {
        hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body ? json_body : "{}");
    }

    CURLcode res = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    if (out_code) *out_code = code;

    if (hdrs) curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    if (res != CURLE_OK) {
        free(buf.data);
        return NULL;
    }
    return buf.data;
}

/* Minimal JSON string field extractor for tray menu display (no extra libs). */
static int json_extract_str(const char *json, const char *key, char *out, size_t out_sz) {
    if (!json || !key || !out || out_sz == 0) return 0;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_sz) {
        if (*p == '\\' && *(p + 1)) p++;
        out[i++] = *p++;
    }
    out[i] = '\0';
    return 1;
}

static void open_url(const char *url) {
    pid_t pid = fork();
    if (pid == 0) {
        execlp("xdg-open", "xdg-open", url, (char *)NULL);
        _exit(127);
    }
}

static void ensure_daemon_running(void) {
    long code = 0;
    char *h = http_call("GET", "/health", NULL, &code);
    if (h && code == 200) {
        free(h);
        return;
    }
    free(h);

    /* Spawn `eureka serve` next to us or on PATH */
    pid_t pid = fork();
    if (pid == 0) {
        execlp("eureka", "eureka", "serve", (char *)NULL);
        _exit(127);
    }
    if (pid > 0) {
        g_daemon_pid = pid;
        struct timespec ts = { 0, 100000000L };
        for (int i = 0; i < 20; i++) {
            nanosleep(&ts, NULL);
            char *r = http_call("GET", "/health", NULL, &code);
            if (r && code == 200) {
                free(r);
                break;
            }
            free(r);
        }
    }
}

static void on_open_chat(GtkMenuItem *item, gpointer data) {
    (void)item;
    const char *suffix = (const char *)data;
    char url[512];
    snprintf(url, sizeof(url), "%s%s", g_base_url, suffix ? suffix : "/");
    open_url(url);
}

static void on_copy_api(GtkMenuItem *item, gpointer data) {
    (void)item; (void)data;
    char api[300];
    snprintf(api, sizeof(api), "%s/v1", g_base_url);
    GtkClipboard *cb = gtk_clipboard_get(GDK_SELECTION_CLIPBOARD);
    gtk_clipboard_set_text(cb, api, -1);
}

static void on_unload_models(GtkMenuItem *item, gpointer data) {
    (void)item; (void)data;
    long code = 0;
    char *r = http_call("POST", "/v1/eureka/models/unload", "{}", &code);
    free(r);
}

static void on_load_model(GtkMenuItem *item, gpointer data) {
    (void)item;
    const char *model_id = (const char *)data;
    char body[256];
    snprintf(body, sizeof(body), "{\"model\":\"%s\"}", model_id);
    long code = 0;
    char *r = http_call("POST", "/v1/eureka/models/load", body, &code);
    free(r);
}

static void on_quit(GtkMenuItem *item, gpointer data) {
    (void)item; (void)data;
    if (g_daemon_pid > 0) {
        kill(g_daemon_pid, SIGTERM);
        waitpid(g_daemon_pid, NULL, WNOHANG);
    }
    gtk_main_quit();
}

static GtkWidget *build_tray_menu(void) {
    GtkWidget *menu = gtk_menu_new();
    long code = 0;
    char *st = http_call("GET", "/v1/eureka/status", NULL, &code);

    char gpu[128] = "Local GPU";
    char loaded_id[128] = "";
    int is_online = (st && code == 200);
    if (is_online) {
        json_extract_str(st, "gpu_name", gpu, sizeof(gpu));
        json_extract_str(st, "model_id", loaded_id, sizeof(loaded_id));
    }

    char hdr_lbl[512];
    snprintf(hdr_lbl, sizeof(hdr_lbl), "Eureka · %s (%s)",
             is_online ? g_base_url + 7 : "offline", gpu);
    GtkWidget *hdr = gtk_menu_item_new_with_label(hdr_lbl);
    gtk_widget_set_sensitive(hdr, FALSE);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), hdr);

    GtkWidget *open_item = gtk_menu_item_new_with_label("Open Chat & Creative Studio");
    g_signal_connect(open_item, "activate", G_CALLBACK(on_open_chat), (gpointer)"/");
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), open_item);

    GtkWidget *copy_item = gtk_menu_item_new_with_label("Copy Local API URL (/v1)");
    g_signal_connect(copy_item, "activate", G_CALLBACK(on_copy_api), NULL);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), copy_item);

    gtk_menu_shell_append(GTK_MENU_SHELL(menu), gtk_separator_menu_item_new());

    char res_lbl[256];
    if (loaded_id[0] != '\0') {
        snprintf(res_lbl, sizeof(res_lbl), "Active: %s — Unload (0 GB VRAM)", loaded_id);
        GtkWidget *unload = gtk_menu_item_new_with_label(res_lbl);
        g_signal_connect(unload, "activate", G_CALLBACK(on_unload_models), NULL);
        gtk_menu_shell_append(GTK_MENU_SHELL(menu), unload);
    } else {
        GtkWidget *idle = gtk_menu_item_new_with_label("Idle · 0 GB VRAM resident");
        gtk_widget_set_sensitive(idle, FALSE);
        gtk_menu_shell_append(GTK_MENU_SHELL(menu), idle);
    }

    gtk_menu_shell_append(GTK_MENU_SHELL(menu), gtk_separator_menu_item_new());

    /* Quick Model Switcher submenu */
    GtkWidget *models_root = gtk_menu_item_new_with_label("Quick Load Model");
    GtkWidget *models_sub = gtk_menu_new();
    const char *quick_models[][2] = {
        { "Qwen 4 35B-A3B (UD-IQ4_XS · 24 GB+)", "qwen4-35b-a3b" },
        { "Qwen 3.5 9B (Q4_K_M · 12 GB+)", "qwen3.5-9b" },
        { "Qwen 3.5 4B (Q4_K_M · 8 GB+)", "qwen3.5-4b" },
        { "Inkling 2 Mini 26B-A3B (24 GB+)", "inkling-2-mini" },
        { "Kev 4B Decision (/v1/systemone)", "kev-4b-decision" },
    };
    for (size_t i = 0; i < sizeof(quick_models) / sizeof(quick_models[0]); i++) {
        GtkWidget *mi = gtk_menu_item_new_with_label(quick_models[i][0]);
        g_signal_connect(mi, "activate", G_CALLBACK(on_load_model), (gpointer)quick_models[i][1]);
        gtk_menu_shell_append(GTK_MENU_SHELL(models_sub), mi);
    }
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(models_root), models_sub);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), models_root);

    /* Creative Studio submenu */
    GtkWidget *cre_root = gtk_menu_item_new_with_label("Creative Studio (Zero-Python)");
    GtkWidget *cre_sub = gtk_menu_new();
    const char *cre_items[] = {
        "Image · FLUX.2 Klein / Z-Image-Turbo",
        "Video · Wan 2.2 / LTX-2.3 Joint A/V",
        "3D · TRELLIS.2 PBR / IDOL 1M 3DGS",
        "Music · ACE-Step 1.5-XL (48 kHz)"
    };
    for (size_t i = 0; i < sizeof(cre_items) / sizeof(cre_items[0]); i++) {
        GtkWidget *mi = gtk_menu_item_new_with_label(cre_items[i]);
        g_signal_connect(mi, "activate", G_CALLBACK(on_open_chat), (gpointer)"/#creative");
        gtk_menu_shell_append(GTK_MENU_SHELL(cre_sub), mi);
    }
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(cre_root), cre_sub);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), cre_root);

    gtk_menu_shell_append(GTK_MENU_SHELL(menu), gtk_separator_menu_item_new());

    GtkWidget *quit = gtk_menu_item_new_with_label("Quit Eureka");
    g_signal_connect(quit, "activate", G_CALLBACK(on_quit), NULL);
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), quit);

    gtk_widget_show_all(menu);
    free(st);
    return menu;
}

G_GNUC_BEGIN_IGNORE_DEPRECATIONS
static void on_tray_popup(GtkStatusIcon *icon, guint button, guint activate_time, gpointer data) {
    (void)data;
    if (g_menu) gtk_widget_destroy(g_menu);
    g_menu = build_tray_menu();
    gtk_menu_popup(GTK_MENU(g_menu), NULL, NULL, gtk_status_icon_position_menu, icon, button, activate_time);
}

static void on_tray_activate(GtkStatusIcon *icon, gpointer data) {
    (void)icon; (void)data;
    open_url(g_base_url);
}
G_GNUC_END_IGNORE_DEPRECATIONS

int main(int argc, char **argv) {
    int check_only = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) {
            snprintf(g_base_url, sizeof(g_base_url), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--check") == 0) {
            check_only = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: eureka-tray [--url http://127.0.0.1:9932] [--check]\n");
            return 0;
        }
    }

    curl_global_init(CURL_GLOBAL_DEFAULT);

    if (check_only) {
        long code = 0;
        char *st = http_call("GET", "/v1/eureka/status", NULL, &code);
        if (!st || code != 200) {
            fprintf(stderr, "eureka-tray --check: daemon unreachable at %s (HTTP %ld)\n", g_base_url, code);
            free(st);
            curl_global_cleanup();
            return 1;
        }
        char gpu[128] = "unknown";
        char ver[64] = "unknown";
        json_extract_str(st, "gpu_name", gpu, sizeof(gpu));
        json_extract_str(st, "version", ver, sizeof(ver));
        printf("eureka-tray ok: connected to %s (Eureka v%s · %s)\n", g_base_url, ver, gpu);
        free(st);
        curl_global_cleanup();
        return 0;
    }

    ensure_daemon_running();
    gtk_init(&argc, &argv);

    G_GNUC_BEGIN_IGNORE_DEPRECATIONS
    GtkStatusIcon *tray = gtk_status_icon_new_from_icon_name("applications-science");
    gtk_status_icon_set_tooltip_text(tray, "Eureka Engine — Local AI (localhost:9932)");
    gtk_status_icon_set_visible(tray, TRUE);
    g_signal_connect(tray, "popup-menu", G_CALLBACK(on_tray_popup), NULL);
    g_signal_connect(tray, "activate", G_CALLBACK(on_tray_activate), NULL);
    G_GNUC_END_IGNORE_DEPRECATIONS

    gtk_main();
    curl_global_cleanup();
    return 0;
}

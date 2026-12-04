// Eureka.exe — Ultra-light native Windows 11 System Tray App (< 1 MB, zero Electron).
// Auto-launches `eureka.exe serve` in the background, speaks to http://127.0.0.1:9932/v1/eureka/*
// over WinHTTP, registers the `eureka://` URI scheme, and provides quick access to Chat,
// Decision Models, Creative Studio, and instant VRAM unload.

#include <windows.h>
#include <shellapi.h>
#include <winhttp.h>
#include <string>
#include <vector>

namespace {

constexpr UINT WM_TRAYICON = WM_USER + 42;
constexpr UINT ID_OPEN_CHAT = 1001;
constexpr UINT ID_COPY_API = 1002;
constexpr UINT ID_UNLOAD_ALL = 1003;
constexpr UINT ID_CREATIVE_IMG = 1004;
constexpr UINT ID_CREATIVE_VID = 1005;
constexpr UINT ID_CREATIVE_3D = 1006;
constexpr UINT ID_CREATIVE_MUS = 1007;
constexpr UINT ID_LOAD_QWEN4 = 1010;
constexpr UINT ID_LOAD_QWEN35_9B = 1011;
constexpr UINT ID_LOAD_QWEN35_4B = 1012;
constexpr UINT ID_LOAD_KEV4B = 1013;
constexpr UINT ID_EDIT_CONFIG = 1020;
constexpr UINT ID_QUIT = 1099;

constexpr INTERNET_PORT kPort = 9932;
NOTIFYICONDATAW g_nid{};
PROCESS_INFORMATION g_daemon{};
bool g_owns_daemon = false;

std::string WinHttpRequest(const wchar_t* method, const wchar_t* path, const std::string& body = "") {
    std::string out;
    HINTERNET hSession = WinHttpOpen(L"EurekaTray/0.5", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    if (!hSession) return out;
    HINTERNET hConnect = WinHttpConnect(hSession, L"127.0.0.1", kPort, 0);
    if (hConnect) {
        HINTERNET hReq = WinHttpOpenRequest(hConnect, method, path, nullptr, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
        if (hReq) {
            const wchar_t* hdr = body.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : L"Content-Type: application/json\r\n";
            BOOL ok = WinHttpSendRequest(hReq, hdr, hdr ? -1L : 0,
                                         body.empty() ? WINHTTP_NO_REQUEST_DATA : (LPVOID)body.data(),
                                         static_cast<DWORD>(body.size()),
                                         static_cast<DWORD>(body.size()), 0);
            if (ok && WinHttpReceiveResponse(hReq, nullptr)) {
                DWORD avail = 0;
                while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
                    std::string chunk(avail, '\0');
                    DWORD read = 0;
                    if (WinHttpReadData(hReq, chunk.data(), avail, &read)) {
                        out.append(chunk.data(), read);
                    }
                }
            }
            WinHttpCloseHandle(hReq);
        }
        WinHttpCloseHandle(hConnect);
    }
    WinHttpCloseHandle(hSession);
    return out;
}

void RegisterEurekaProtocol() {
    wchar_t exePath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    HKEY hKey = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\Classes\\eureka", 0, nullptr, 0, KEY_WRITE, nullptr, &hKey, nullptr) == ERROR_SUCCESS) {
        const wchar_t* desc = L"URL:Eureka Engine Protocol";
        RegSetValueExW(hKey, nullptr, 0, REG_SZ, reinterpret_cast<const BYTE*>(desc), static_cast<DWORD>((wcslen(desc) + 1) * sizeof(wchar_t)));
        RegSetValueExW(hKey, L"URL Protocol", 0, REG_SZ, reinterpret_cast<const BYTE*>(L""), sizeof(wchar_t));
        RegCloseKey(hKey);
    }
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\Classes\\eureka\\shell\\open\\command", 0, nullptr, 0, KEY_WRITE, nullptr, &hKey, nullptr) == ERROR_SUCCESS) {
        std::wstring cmd = L"\"";
        cmd += exePath;
        cmd += L"\" \"%1\"";
        RegSetValueExW(hKey, nullptr, 0, REG_SZ, reinterpret_cast<const BYTE*>(cmd.c_str()), static_cast<DWORD>((cmd.size() + 1) * sizeof(wchar_t)));
        RegCloseKey(hKey);
    }
}

void EnsureDaemonRunning() {
    if (!WinHttpRequest(L"GET", L"/health").empty()) return;
    wchar_t exePath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    std::wstring dir(exePath);
    auto slash = dir.find_last_of(L"\\/");
    std::wstring cmd = (slash != std::wstring::npos ? dir.substr(0, slash + 1) : L"") + L"eureka.exe serve";

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &g_daemon)) {
        g_owns_daemon = true;
    }
}

void CopyToClipboard(const wchar_t* text) {
    if (!OpenClipboard(nullptr)) return;
    EmptyClipboard();
    size_t bytes = (wcslen(text) + 1) * sizeof(wchar_t);
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (mem) {
        memcpy(GlobalLock(mem), text, bytes);
        GlobalUnlock(mem);
        SetClipboardData(CF_UNICODETEXT, mem);
    }
    CloseClipboard();
}

void ShowContextMenu(HWND hwnd) {
    HMENU menu = CreatePopupMenu();
    std::string st = WinHttpRequest(L"GET", L"/v1/eureka/status");
    bool online = !st.empty();

    AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, online ? L"Eureka · localhost:9932 (Online)" : L"Eureka · Starting…");
    AppendMenuW(menu, MF_STRING, ID_OPEN_CHAT, L"Open Chat && Creative Studio");
    AppendMenuW(menu, MF_STRING, ID_COPY_API, L"Copy API Base URL (localhost:9932/v1)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_UNLOAD_ALL, L"Unload Active Model (0 GB VRAM)");

    HMENU modelsMenu = CreatePopupMenu();
    AppendMenuW(modelsMenu, MF_STRING, ID_LOAD_QWEN4, L"Qwen 4 35B-A3B (UD-IQ4_XS)");
    AppendMenuW(modelsMenu, MF_STRING, ID_LOAD_QWEN35_9B, L"Qwen 3.5 9B (Q4_K_M)");
    AppendMenuW(modelsMenu, MF_STRING, ID_LOAD_QWEN35_4B, L"Qwen 3.5 4B (Q4_K_M)");
    AppendMenuW(modelsMenu, MF_STRING, ID_LOAD_KEV4B, L"Kev 4B Decision (/v1/systemone)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(modelsMenu), L"Load Model");

    HMENU creMenu = CreatePopupMenu();
    AppendMenuW(creMenu, MF_STRING, ID_CREATIVE_IMG, L"Image · FLUX.2 / Z-Image-Turbo");
    AppendMenuW(creMenu, MF_STRING, ID_CREATIVE_VID, L"Video · Wan 2.2 / LTX-2.3 A/V");
    AppendMenuW(creMenu, MF_STRING, ID_CREATIVE_3D, L"3D · TRELLIS.2 PBR / IDOL 3DGS");
    AppendMenuW(creMenu, MF_STRING, ID_CREATIVE_MUS, L"Music · ACE-Step 1.5-XL (48 kHz)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(creMenu), L"Creative Studio");

    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_EDIT_CONFIG, L"Open config.toml");
    AppendMenuW(menu, MF_STRING, ID_QUIT, L"Quit Eureka");

    POINT pt{};
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd);
    TrackPopupMenu(menu, TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd, nullptr);
    DestroyMenu(menu);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_TRAYICON:
            if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) {
                ShowContextMenu(hwnd);
            } else if (lParam == WM_LBUTTONUP || lParam == WM_LBUTTONDBLCLK) {
                ShellExecuteW(nullptr, L"open", L"http://127.0.0.1:9932/", nullptr, nullptr, SW_SHOWNORMAL);
            }
            return 0;
        case WM_COMMAND:
            switch (LOWORD(wParam)) {
                case ID_OPEN_CHAT:
                    ShellExecuteW(nullptr, L"open", L"http://127.0.0.1:9932/", nullptr, nullptr, SW_SHOWNORMAL);
                    break;
                case ID_COPY_API:
                    CopyToClipboard(L"http://127.0.0.1:9932/v1");
                    break;
                case ID_UNLOAD_ALL:
                    WinHttpRequest(L"POST", L"/v1/eureka/models/unload", "{}");
                    break;
                case ID_LOAD_QWEN4:
                    WinHttpRequest(L"POST", L"/v1/eureka/models/load", R"({"model":"qwen4-35b-a3b"})");
                    break;
                case ID_LOAD_QWEN35_9B:
                    WinHttpRequest(L"POST", L"/v1/eureka/models/load", R"({"model":"qwen3.5-9b"})");
                    break;
                case ID_LOAD_QWEN35_4B:
                    WinHttpRequest(L"POST", L"/v1/eureka/models/load", R"({"model":"qwen3.5-4b"})");
                    break;
                case ID_LOAD_KEV4B:
                    WinHttpRequest(L"POST", L"/v1/eureka/models/load", R"({"model":"kev-4b-decision"})");
                    break;
                case ID_CREATIVE_IMG:
                case ID_CREATIVE_VID:
                case ID_CREATIVE_3D:
                case ID_CREATIVE_MUS:
                    ShellExecuteW(nullptr, L"open", L"http://127.0.0.1:9932/#creative", nullptr, nullptr, SW_SHOWNORMAL);
                    break;
                case ID_EDIT_CONFIG: {
                    wchar_t appdata[MAX_PATH]{};
                    if (GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH)) {
                        std::wstring cfg = std::wstring(appdata) + L"\\Eureka\\config.toml";
                        ShellExecuteW(nullptr, L"open", cfg.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    }
                    break;
                }
                case ID_QUIT:
                    PostQuitMessage(0);
                    break;
            }
            return 0;
        case WM_DESTROY:
            Shell_NotifyIconW(NIM_DELETE, &g_nid);
            if (g_owns_daemon && g_daemon.hProcess) {
                TerminateProcess(g_daemon.hProcess, 0);
                CloseHandle(g_daemon.hProcess);
                CloseHandle(g_daemon.hThread);
            }
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int) {
    RegisterEurekaProtocol();
    EnsureDaemonRunning();

    const wchar_t* cls = L"EurekaTrayWindowClass";
    WNDCLASSW wc{};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = cls;
    RegisterClassW(&wc);

    HWND hwnd = CreateWindowExW(0, cls, L"Eureka", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    if (!hwnd) return 1;

    g_nid.cbSize = sizeof(g_nid);
    g_nid.hWnd = hwnd;
    g_nid.uID = 1;
    g_nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    g_nid.uCallbackMessage = WM_TRAYICON;
    g_nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wcscpy_s(g_nid.szTip, L"Eureka Engine · localhost:9932");
    Shell_NotifyIconW(NIM_ADD, &g_nid);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return 0;
}

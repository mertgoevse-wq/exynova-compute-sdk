#ifdef EXYNOVA_BUILD_JNI

#include "exynova/exynova_c_api.h"
#include "exynova/backend_registry.h"

#include <jni.h>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::mutex g_jni_mutex;
exynova_context_t g_jni_ctx = nullptr;

std::string json_escape(const char* s) {
    if (!s) {
        return "";
    }
    std::string out;
    for (const char* p = s; *p != '\0'; ++p) {
        switch (*p) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:   out.push_back(*p); break;
        }
    }
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeInitialize(JNIEnv* /*env*/, jclass /*clazz*/) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    if (g_jni_ctx != nullptr) {
        return static_cast<jint>(EXYNOVA_STATUS_OK);
    }
    const exynova_status_t st = exynova_initialize(&g_jni_ctx);
    return static_cast<jint>(st);
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeListBackendsJson(JNIEnv* env, jclass /*clazz*/) {
    std::lock_guard<std::mutex> lock(g_jni_mutex);
    if (g_jni_ctx == nullptr) {
        if (exynova_initialize(&g_jni_ctx) != EXYNOVA_STATUS_OK) {
            return env->NewStringUTF("[]");
        }
    }

    uint32_t count = 0;
    if (exynova_list_backends(g_jni_ctx, nullptr, 0, &count) != EXYNOVA_STATUS_OK || count == 0) {
        return env->NewStringUTF("[]");
    }

    std::vector<exynova_backend_info_t> infos(count);
    uint32_t actual = 0;
    if (exynova_list_backends(g_jni_ctx, infos.data(), count, &actual) != EXYNOVA_STATUS_OK) {
        return env->NewStringUTF("[]");
    }

    std::ostringstream oss;
    oss << "[";
    for (uint32_t i = 0; i < actual; ++i) {
        if (i > 0) {
            oss << ",";
        }
        const auto kind = static_cast<exynova::runtime::BackendKind>(infos[i].kind);
        const auto status = static_cast<exynova::runtime::CapabilityStatus>(infos[i].status);
        oss << "{"
            << "\"kind\":\"" << exynova::runtime::to_string(kind) << "\","
            << "\"status\":\"" << exynova::runtime::to_string(status) << "\","
            << "\"name\":\"" << json_escape(infos[i].name) << "\","
            << "\"device_name\":\"" << json_escape(infos[i].device_name) << "\","
            << "\"details\":\"" << json_escape(infos[i].details) << "\""
            << "}";
    }
    oss << "]";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_exynova_lab_ExyNovaNative_nativeVersion(JNIEnv* env, jclass /*clazz*/) {
    return env->NewStringUTF(exynova_version_string());
}

} // extern "C"

#endif // EXYNOVA_BUILD_JNI

// JNI bridge for Reader's Recorder: load a ggml model, transcribe 16 kHz mono float PCM,
// read the segments back, report progress, allow a cancel. Adapted from whisper.cpp's
// Android example (MIT).
#include <jni.h>
#include <unistd.h>
#include <android/log.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "whisper.h"
#include "pyannet.h"

#define TAG "ReadersWhisper"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

static atomic_int g_progress = 0;
static atomic_bool g_abort = false;

static void on_progress(struct whisper_context * ctx, struct whisper_state * state, int progress, void * user) {
    (void) ctx; (void) state; (void) user;
    atomic_store(&g_progress, progress);
}

static bool on_abort(void * user) {
    (void) user;
    return atomic_load(&g_abort);
}


/* A model handed over by the sibling app is a file descriptor named "/proc/self/fd/N". Opening
 * that path again is a new open of another app's private file, which SELinux refuses, while the
 * descriptor itself may be read: so the model is read through whisper's loader interface, from a
 * duplicate of the descriptor, rewound. */
struct fd_reader { int fd; int eof; };
static size_t fd_read(void * ctx, void * out, size_t n) {
    struct fd_reader * r = (struct fd_reader *) ctx;
    size_t got = 0;
    while (got < n) {
        ssize_t k = read(r->fd, (char *) out + got, n - got);
        if (k <= 0) { r->eof = 1; break; }
        got += (size_t) k;
    }
    return got;
}
static bool fd_eof(void * ctx) { return ((struct fd_reader *) ctx)->eof != 0; }
static void fd_close(void * ctx) { struct fd_reader * r = (struct fd_reader *) ctx; close(r->fd); free(r); }
static struct whisper_context * init_from_fd(const char * path, struct whisper_context_params cp) {
    int fd = dup(atoi(path + 14));
    if (fd < 0) return NULL;
    lseek(fd, 0, SEEK_SET);
    struct fd_reader * r = malloc(sizeof *r);
    if (!r) { close(fd); return NULL; }
    r->fd = fd; r->eof = 0;
    struct whisper_model_loader loader = { r, fd_read, fd_eof, fd_close };
    return whisper_init_with_params(&loader, cp);
}

JNIEXPORT jlong JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_initContext(JNIEnv *env, jclass cls, jstring path) {
    (void) cls;
    if (!path) return 0;
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    if (!p) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return 0;
    }
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    struct whisper_context *ctx = strncmp(p, "/proc/self/fd/", 14) == 0 ? init_from_fd(p, cp) : whisper_init_from_file_with_params(p, cp);
    (*env)->ReleaseStringUTFChars(env, path, p);
    return (jlong) ctx;
}

JNIEXPORT void JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_freeContext(JNIEnv *env, jclass cls, jlong ptr) {
    (void) env; (void) cls;
    if (ptr) whisper_free((struct whisper_context *) ptr);
}

/** Returns 0 on success, -1 on failure, 1 when cancelled. */
JNIEXPORT jint JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_fullTranscribe(JNIEnv *env, jclass cls, jlong ptr, jint threads, jstring language, jstring prompt, jstring vadModel, jint vadPadMs, jfloatArray audio) {
    (void) cls;
    struct whisper_context *ctx = (struct whisper_context *) ptr;
    if (!ctx || !audio) return -1;
    const jsize n = (*env)->GetArrayLength(env, audio);
    if (n <= 0) return -1;
    jfloat *data = (*env)->GetFloatArrayElements(env, audio, NULL);
    if (!data) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return -1;
    }
    const char *lang = language ? (*env)->GetStringUTFChars(env, language, NULL) : NULL;
    const char *hint = (prompt && !(*env)->ExceptionCheck(env)) ? (*env)->GetStringUTFChars(env, prompt, NULL) : NULL;
    const char *vad = (vadModel && !(*env)->ExceptionCheck(env)) ? (*env)->GetStringUTFChars(env, vadModel, NULL) : NULL;
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        if (lang) (*env)->ReleaseStringUTFChars(env, language, lang);
        if (hint) (*env)->ReleaseStringUTFChars(env, prompt, hint);
        if (vad) (*env)->ReleaseStringUTFChars(env, vadModel, vad);
        (*env)->ReleaseFloatArrayElements(env, audio, data, JNI_ABORT);
        return -1;
    }

    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.print_realtime = false;
    params.print_progress = false;
    params.print_timestamps = false;
    params.print_special = false;
    params.translate = false;
    params.language = (lang && lang[0]) ? lang : "auto";
    params.detect_language = false;
    params.n_threads = threads;
    // Each thirty-second window is decoded with the caller's prompt only, not with the text of the
    // window before: with that text carried along, whisper that starts repeating a sentence repeats
    // it for the rest of the piece ("How do we know how to make sense of self?" four hundred times
    // in one talk on a phone). The style sentence and the tail of the previous piece still come
    // through the prompt, so punctuation does not suffer.
    params.no_context = true;
    params.single_segment = false;
    params.suppress_blank = true;
    params.suppress_nst = true;
    params.progress_callback = on_progress;
    params.abort_callback = on_abort;
    // A well-punctuated prompt: Whisper imitates its style (sentences, commas, capitals).
    if (hint && hint[0]) params.initial_prompt = hint;
    // Silero finds the speech and the silence is not decoded at all. Measured: on speech with
    // pauses, a tenth of the time and two points of error saved with the ordinary model; on
    // speech with no silence, neither gain nor loss. The padding is not decoration — at 30 ms
    // the first words of a sentence are eaten.
    if (vad && vad[0]) {
        params.vad = true;
        params.vad_model_path = vad;
        params.vad_params = whisper_vad_default_params();
        params.vad_params.speech_pad_ms = vadPadMs;
    }

    atomic_store(&g_progress, 0);
    atomic_store(&g_abort, false);
    int rc = whisper_full(ctx, params, data, n);
    // A detector that cannot be loaded must not cost the transcription: whichever way it failed,
    // the piece is done again plainly rather than handed back empty.
    if (rc != 0 && params.vad && !atomic_load(&g_abort)) {
        LOGI("voice detection failed (%d); transcribing without it", rc);
        params.vad = false;
        atomic_store(&g_progress, 0);
        rc = whisper_full(ctx, params, data, n);
    }
    (*env)->ReleaseFloatArrayElements(env, audio, data, JNI_ABORT);
    if (lang) (*env)->ReleaseStringUTFChars(env, language, lang);
    if (hint) (*env)->ReleaseStringUTFChars(env, prompt, hint);
    if (vad) (*env)->ReleaseStringUTFChars(env, vadModel, vad);
    if (atomic_load(&g_abort)) return 1;
    return rc == 0 ? 0 : -1;
}

JNIEXPORT void JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_cancel(JNIEnv *env, jclass cls) {
    (void) env; (void) cls;
    atomic_store(&g_abort, true);
}

JNIEXPORT jint JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_progress(JNIEnv *env, jclass cls) {
    (void) env; (void) cls;
    return atomic_load(&g_progress);
}

JNIEXPORT jint JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_segmentCount(JNIEnv *env, jclass cls, jlong ptr) {
    (void) env; (void) cls;
    return whisper_full_n_segments((struct whisper_context *) ptr);
}

JNIEXPORT jstring JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_segmentText(JNIEnv *env, jclass cls, jlong ptr, jint i) {
    (void) cls;
    return (*env)->NewStringUTF(env, whisper_full_get_segment_text((struct whisper_context *) ptr, i));
}

JNIEXPORT jlong JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_segmentT0(JNIEnv *env, jclass cls, jlong ptr, jint i) {
    (void) env; (void) cls;
    return whisper_full_get_segment_t0((struct whisper_context *) ptr, i);
}

JNIEXPORT jlong JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_segmentT1(JNIEnv *env, jclass cls, jlong ptr, jint i) {
    (void) env; (void) cls;
    return whisper_full_get_segment_t1((struct whisper_context *) ptr, i);
}

JNIEXPORT jstring JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_detectedLanguage(JNIEnv *env, jclass cls, jlong ptr) {
    (void) cls;
    int id = whisper_full_lang_id((struct whisper_context *) ptr);
    const char *s = id >= 0 ? whisper_lang_str(id) : "";
    return (*env)->NewStringUTF(env, s ? s : "");
}

/* ── Which language is spoken: whisper's own guess, one passage at a time ─────────────────── */

JNIEXPORT jint JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_languageCount(JNIEnv *env, jclass cls) {
    (void) env; (void) cls;
    return whisper_lang_max_id() + 1;
}

JNIEXPORT jstring JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_languageCode(JNIEnv *env, jclass cls, jint id) {
    (void) cls;
    const char *s = whisper_lang_str(id);
    return (*env)->NewStringUTF(env, s ? s : "");
}

/** The probability of each language (indexed as languageCode) in the first thirty seconds of
 *  [audio]; null on failure. One pass of the encoder, no decoding. */
JNIEXPORT jfloatArray JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_languageProbs(JNIEnv *env, jclass cls, jlong ptr, jint threads, jfloatArray audio) {
    (void) cls;
    struct whisper_context *ctx = (struct whisper_context *) ptr;
    if (!ctx || !audio) return NULL;
    const jsize n = (*env)->GetArrayLength(env, audio);
    if (n <= 0) return NULL;
    const int count = whisper_lang_max_id() + 1;
    float *probs = calloc((size_t) count, sizeof(float));
    if (!probs) return NULL;
    jfloat *data = (*env)->GetFloatArrayElements(env, audio, NULL);
    if (!data) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        free(probs);
        return NULL;
    }
    jfloatArray result = NULL;
    if (whisper_pcm_to_mel(ctx, data, n, threads) == 0 && whisper_lang_auto_detect(ctx, 0, threads, probs) >= 0) {
        result = (*env)->NewFloatArray(env, count);
        if (result) (*env)->SetFloatArrayRegion(env, result, 0, count, probs);
    }
    (*env)->ReleaseFloatArrayElements(env, audio, data, JNI_ABORT);
    free(probs);
    return result;
}

/** The share (0–1) of [audio] in which Silero hears speech; −1 when the detector cannot be had. */
JNIEXPORT jfloat JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_speechShare(JNIEnv *env, jclass cls, jstring vadModel, jint threads, jfloatArray audio) {
    (void) cls;
    if (!vadModel || !audio) return -1.0f;
    const jsize n = (*env)->GetArrayLength(env, audio);
    if (n <= 0) return -1.0f;
    const char *path = (*env)->GetStringUTFChars(env, vadModel, NULL);
    if (!path) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return -1.0f;
    }
    struct whisper_vad_context_params cp = whisper_vad_default_context_params();
    cp.n_threads = threads;
    cp.use_gpu = false;
    struct whisper_vad_context *vctx = whisper_vad_init_from_file_with_params(path, cp);
    (*env)->ReleaseStringUTFChars(env, vadModel, path);
    if (!vctx) return -1.0f;
    jfloat *data = (*env)->GetFloatArrayElements(env, audio, NULL);
    if (!data) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        whisper_vad_free(vctx);
        return -1.0f;
    }
    float share = -1.0f;
    if (whisper_vad_detect_speech(vctx, data, n)) {
        const int frames = whisper_vad_n_probs(vctx);
        const float *p = whisper_vad_probs(vctx);
        int speech = 0;
        for (int i = 0; i < frames; i++) if (p[i] > 0.5f) speech++;
        share = frames > 0 ? (float) speech / (float) frames : 0.0f;
    }
    (*env)->ReleaseFloatArrayElements(env, audio, data, JNI_ABORT);
    whisper_vad_free(vctx);
    return share;
}

JNIEXPORT jstring JNICALL
Java_com_freedomfighter_readers_speech_whisper_WhisperLib_systemInfo(JNIEnv *env, jclass cls) {
    (void) cls;
    return (*env)->NewStringUTF(env, whisper_print_system_info());
}

/* ── Voices: pyannote's segmentation network, in pyannet.c ───────────────────────────────── */

JNIEXPORT jlong JNICALL
Java_com_freedomfighter_readers_speech_whisper_VoicesLib_initModel(JNIEnv *env, jclass cls, jbyteArray bytes) {
    (void) cls;
    if (!bytes) return 0;
    const jsize n = (*env)->GetArrayLength(env, bytes);
    if (n <= 0) return 0;
    jbyte *data = (*env)->GetByteArrayElements(env, bytes, NULL);
    if (!data) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return 0;
    }
    pyannet *m = pyannet_load(data, (size_t) n);
    (*env)->ReleaseByteArrayElements(env, bytes, data, JNI_ABORT);
    if (!m) LOGI("voices: not the segmentation model (%d bytes)", (int) n);
    return (jlong) m;
}

JNIEXPORT void JNICALL
Java_com_freedomfighter_readers_speech_whisper_VoicesLib_freeModel(JNIEnv *env, jclass cls, jlong ptr) {
    (void) env; (void) cls;
    if (ptr) pyannet_free((pyannet *) ptr);
}

/** The network over pcm[offset, offset + n): frames × 7 log-probabilities, flat; null when it failed. */
JNIEXPORT jfloatArray JNICALL
Java_com_freedomfighter_readers_speech_whisper_VoicesLib_run(JNIEnv *env, jclass cls, jlong ptr, jfloatArray pcm, jint offset, jint n) {
    (void) cls;
    const pyannet *m = (const pyannet *) ptr;
    if (!m || !pcm || offset < 0 || n <= 0 || (jlong) offset + (jlong) n > (jlong) (*env)->GetArrayLength(env, pcm)) return NULL;
    const int frames = pyannet_frames(m, n);
    if (frames <= 0) return (*env)->NewFloatArray(env, 0);
    /* only the window is copied out of the (possibly long) piece */
    float *window = malloc((size_t) n * sizeof(float));
    float *out = malloc((size_t) frames * PYANNET_CLASSES * sizeof(float));
    jfloatArray result = NULL;
    if (window && out) {
        (*env)->GetFloatArrayRegion(env, pcm, offset, n, window);
        int got = 0;
        if (pyannet_run(m, window, n, out, &got) == 0 && got == frames) {
            result = (*env)->NewFloatArray(env, frames * PYANNET_CLASSES);
            if (result) (*env)->SetFloatArrayRegion(env, result, 0, frames * PYANNET_CLASSES, out);
        }
    }
    free(window);
    free(out);
    return result;
}

package com.qwen.tts.studio.p3

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.io.File
import java.security.KeyStore
import java.security.MessageDigest
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Persistent Worker settings. The bearer token is encrypted with a non-exportable Android Keystore key. */
object P3WorkerSettings {
    const val DEFAULT_COORDINATOR_URL = "http://192.168.3.87:18763"
    const val DEFAULT_NODE_ID = "android-worker-01"
    private const val PREFS = "p3_worker_settings"
    private const val KEY_ALIAS = "voicestudio_p3_bearer_v1"

    data class Config(
        val url: String,
        val nodeId: String,
        val token: String,
        val fingerprint: String,
        val enabled: Boolean,
        val autoStart: Boolean,
    )

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun load(context: Context): Config {
        val p = prefs(context)
        val encrypted = p.getString("token_enc", null)
        val token = encrypted?.let { runCatching { decrypt(context, it) }.getOrNull() }.orEmpty()
        return Config(
            url = p.getString("url", DEFAULT_COORDINATOR_URL) ?: DEFAULT_COORDINATOR_URL,
            nodeId = p.getString("node", DEFAULT_NODE_ID) ?: DEFAULT_NODE_ID,
            token = token,
            fingerprint = p.getString("model_fingerprint", "") ?: "",
            enabled = p.getBoolean("enabled", false),
            autoStart = p.getBoolean("auto_start", true),
        )
    }

    fun saveConnection(
        context: Context,
        url: String,
        nodeId: String = DEFAULT_NODE_ID,
        token: String? = null,
        fingerprint: String? = null,
    ) {
        require(url.startsWith("http://") || url.startsWith("https://")) { "Invalid coordinator URL" }
        require(nodeId.matches(Regex("[A-Za-z0-9_.-]{1,100}"))) { "Invalid node ID" }
        val edit = prefs(context).edit()
            .putString("url", url.trim().trimEnd('/'))
            .putString("node", nodeId)
        if (!token.isNullOrBlank()) edit.putString("token_enc", encrypt(context, token))
        if (!fingerprint.isNullOrBlank()) {
            require(fingerprint.matches(Regex("[0-9a-f]{64}"))) { "Invalid model fingerprint" }
            edit.putString("model_fingerprint", fingerprint)
        }
        check(edit.commit()) { "Unable to save Worker settings" }
    }

    fun setEnabled(context: Context, enabled: Boolean) {
        check(prefs(context).edit().putBoolean("enabled", enabled).commit())
    }

    fun setAutoStart(context: Context, enabled: Boolean) {
        check(prefs(context).edit().putBoolean("auto_start", enabled).commit())
    }

    private fun key(context: Context): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(KEY_ALIAS, null) as? SecretKey)?.let { return it }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setRandomizedEncryptionRequired(true)
                .build()
        )
        return generator.generateKey()
    }

    private fun encrypt(context: Context, value: String): String {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key(context))
        val encrypted = cipher.doFinal(value.toByteArray(Charsets.UTF_8))
        val packed = cipher.iv + encrypted
        return Base64.encodeToString(packed, Base64.NO_WRAP)
    }

    private fun decrypt(context: Context, value: String): String {
        val packed = Base64.decode(value, Base64.NO_WRAP)
        require(packed.size > 12) { "Invalid encrypted token" }
        val iv = packed.copyOfRange(0, 12)
        val ciphertext = packed.copyOfRange(12, packed.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key(context), GCMParameterSpec(128, iv))
        return cipher.doFinal(ciphertext).toString(Charsets.UTF_8)
    }
}

/** Fingerprint format exactly matches P3ResidentRuntime.verifyModelIdentity(). */
object P3ModelFingerprint {
    private const val DOMAIN = "voicestudio-android-gguf-v1"
    private const val TALKER = "qwen-talker-0.6b-base-F16.gguf"
    private const val TOKENIZER = "qwen-tokenizer-12hz-F16.gguf"

    fun calculate(context: Context): String {
        val directory = File(context.applicationContext.filesDir, "qwen3-tts-models/f16")
        val digest = MessageDigest.getInstance("SHA-256")
        digest.update(DOMAIN.toByteArray(Charsets.UTF_8))
        for (name in listOf(TOKENIZER, TALKER)) {
            val file = File(directory, name)
            require(file.isFile && file.length() > 0L) { "Missing FP16 model file: $name" }
            val size = file.length()
            val modified = file.lastModified()
            val fileDigest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(1024 * 1024)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    fileDigest.update(buffer, 0, count)
                }
            }
            require(file.length() == size && file.lastModified() == modified) {
                "FP16 model changed while fingerprinting: $name"
            }
            digest.update(0.toByte())
            digest.update(name.toByteArray(Charsets.UTF_8))
            digest.update(0.toByte())
            digest.update(fileDigest.digest())
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }
}

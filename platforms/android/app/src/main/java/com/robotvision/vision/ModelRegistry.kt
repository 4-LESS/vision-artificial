package com.robotvision.vision

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class DepthModelProfile(
    val id: String,
    val file: String,
    val absolutePath: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val norm: String,
    val threads: Int,
    val ortFallbackThreads: Int,
    val ep: String
)

class ModelRegistry(private val context: Context) {
    fun getExternalModelsDir(): File {
        val ext = context.getExternalFilesDir("models")
        if (ext != null && (ext.exists() || ext.mkdirs()) && ext.canWrite()) {
            return ext
        }
        val fallback = File(context.filesDir, "models")
        if (!fallback.exists()) fallback.mkdirs()
        return fallback
    }

    fun loadManifest(): List<DepthModelProfile> {
        val dir = getExternalModelsDir()
        val manifestFile = File(dir, "models_manifest.json")
        if (!manifestFile.exists()) {
            seedDefaults(dir, manifestFile)
        }
        if (!manifestFile.exists()) return emptyList()

        val root = JSONObject(manifestFile.readText())
        val arr = root.optJSONArray("models") ?: return emptyList()
        val list = ArrayList<DepthModelProfile>()
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val fileName = obj.getString("file")
            val modelFile = File(dir, fileName)
            if (modelFile.exists()) {
                val (w, h) = parseInputSize(obj.opt("input_size"))
                list.add(
                    DepthModelProfile(
                        id = obj.getString("id"),
                        file = fileName,
                        absolutePath = modelFile.absolutePath,
                        inputWidth = w,
                        inputHeight = h,
                        norm = obj.optString("norm", "imagenet"),
                        threads = obj.optInt("threads", 4),
                        ortFallbackThreads = obj.optInt("ort_fallback_threads", 1),
                        ep = obj.optString("ep", "xnnpack")
                    )
                )
            }
        }
        return list
    }

    private fun parseInputSize(raw: Any?): Pair<Int, Int> {
        if (raw is JSONArray && raw.length() >= 2) {
            return Pair(raw.optInt(0, 224), raw.optInt(1, 168))
        }
        val sq = (raw as? Number)?.toInt() ?: 224
        return Pair(sq, sq)
    }

    private fun seedDefaults(dir: File, manifestFile: File) {
        runCatching {
            context.assets.open("config/models_manifest.json").use { inp ->
                manifestFile.outputStream().use { out -> inp.copyTo(out) }
            }
        }
        runCatching {
            val defaultAsset = "models/depth_anything_v2_vits_fp16.onnx"
            val dst = File(dir, "depth_anything_v2_vits_fp16.onnx")
            if (!dst.exists()) {
                context.assets.open(defaultAsset).use { inp ->
                    dst.outputStream().use { out -> inp.copyTo(out) }
                }
            }
        }
    }
}

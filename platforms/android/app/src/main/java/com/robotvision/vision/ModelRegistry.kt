package com.robotvision.vision

import android.content.Context
import org.json.JSONObject
import java.io.File

data class DepthModelProfile(
    val id: String,
    val file: String,
    val absolutePath: String,
    val inputSize: Int,
    val norm: String,
    val threads: Int,
    val ep: String
)

class ModelRegistry(private val context: Context) {
    fun getExternalModelsDir(): File {
        val dir = context.getExternalFilesDir("models") ?: File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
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
                list.add(
                    DepthModelProfile(
                        id = obj.getString("id"),
                        file = fileName,
                        absolutePath = modelFile.absolutePath,
                        inputSize = obj.optInt("input_size", 224),
                        norm = obj.optString("norm", "imagenet"),
                        threads = obj.optInt("threads", 4),
                        ep = obj.optString("ep", "cpu")
                    )
                )
            }
        }
        return list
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

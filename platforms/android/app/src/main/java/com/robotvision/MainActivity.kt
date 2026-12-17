package com.robotvision

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.FrameLayout
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.robotvision.camera.CameraController
import com.robotvision.ui.HudController
import com.robotvision.ui.OverlayView
import com.robotvision.ui.ViewMode
import com.robotvision.vision.DepthModelProfile
import com.robotvision.vision.ModelRegistry
import com.robotvision.vision.NativeVisionEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var hudController: HudController
    private lateinit var cameraController: CameraController
    private lateinit var modelRegistry: ModelRegistry
    private val visionEngine = NativeVisionEngine()

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startPipeline()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        previewView = PreviewView(this)
        overlayView = OverlayView(this)
        modelRegistry = ModelRegistry(this)
        hudController = HudController(
            context = this,
            onSelectModel = { profile -> reloadModelAsync(profile) },
            onRefreshModels = { refreshModelsList() }
        )

        val root = FrameLayout(this).apply {
            addView(previewView)
            addView(overlayView)
        }
        hudController.attachTo(root)
        setContentView(root)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startPipeline()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startPipeline() {
        visionEngine.initFromAssets(this)
        refreshModelsList()
        val depthRgba = ByteArray(256 * 256 * 4)
        val depthBmp = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        cameraController = CameraController(this, this, previewView) { nv21, w, h, ts ->
            val mode = hudController.viewMode
            val wantDepth = mode != ViewMode.NORMAL
            val result = visionEngine.processFrame(
                nv21, w, h, ts, wantDepth, overlayView.tapUNorm, overlayView.tapVNorm
            )
            if (result != null) {
                var bmpToDraw: Bitmap? = null
                if (wantDepth && visionEngine.copyDepthRgba(depthRgba)) {
                    depthBmp.copyPixelsFromBuffer(ByteBuffer.wrap(depthRgba))
                    bmpToDraw = depthBmp
                }
                overlayView.updateResult(result, mode, bmpToDraw)
                hudController.updateMetrics(result)
            }
        }
        cameraController.start()
    }

    private fun refreshModelsList() {
        val list = modelRegistry.loadManifest()
        hudController.setModels(list)
        Toast.makeText(this, "Modelos detectados: ${list.size}", Toast.LENGTH_SHORT).show()
    }

    private fun reloadModelAsync(profile: DepthModelProfile) {
        hudController.setLoading(true)
        lifecycleScope.launch {
            val ok = withContext(Dispatchers.IO) { visionEngine.reloadDepthModel(profile) }
            hudController.setLoading(false)
            val msg = if (ok) "Modelo activo: ${profile.id}" else "Error cargando ${profile.id}"
            Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::cameraController.isInitialized) {
            cameraController.shutdown()
        }
    }
}

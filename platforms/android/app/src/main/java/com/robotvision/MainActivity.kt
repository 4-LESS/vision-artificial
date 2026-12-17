package com.robotvision

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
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
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
        overlayView = OverlayView(this)
        modelRegistry = ModelRegistry(this)
        hudController = HudController(
            context = this,
            onSelectModel = { profile -> reloadModelAsync(profile) },
            onRefreshModels = { refreshModelsList() }
        )

        val viewport43 = FrameLayout(this).apply {
            addView(previewView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
            addView(overlayView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        }
        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            addView(viewport43, FrameLayout.LayoutParams(0, 0, Gravity.CENTER))
        }
        root.addOnLayoutChangeListener { _, l, t, r, b, _, _, _, _ ->
            val w = r - l
            val h = b - t
            if (w > 0 && h > 0) {
                val targetW = minOf(w, (h * 4) / 3)
                val targetH = (targetW * 3) / 4
                val lp = viewport43.layoutParams as FrameLayout.LayoutParams
                if (lp.width != targetW || lp.height != targetH) {
                    lp.width = targetW
                    lp.height = targetH
                    viewport43.layoutParams = lp
                }
            }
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
        cameraController = CameraController(this, this, previewView) { image, ts ->
            val mode = hudController.viewMode
            val wantDepth = mode != ViewMode.NORMAL
            val result = visionEngine.processFrame(
                image, ts, wantDepth, overlayView.tapUNorm, overlayView.tapVNorm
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

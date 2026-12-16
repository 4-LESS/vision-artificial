package com.robotvision

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.FrameLayout
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.robotvision.camera.CameraController
import com.robotvision.ui.HudController
import com.robotvision.ui.OverlayView
import com.robotvision.ui.ViewMode
import com.robotvision.vision.NativeVisionEngine
import java.nio.ByteBuffer

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var hudController: HudController
    private lateinit var cameraController: CameraController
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
        hudController = HudController(this)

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

    override fun onDestroy() {
        super.onDestroy()
        if (::cameraController.isInitialized) {
            cameraController.shutdown()
        }
    }
}

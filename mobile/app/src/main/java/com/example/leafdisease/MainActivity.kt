package com.example.leafdisease

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.SystemClock
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.Locale

/**
 * Offline plant-leaf disease classifier.
 *
 * The model (assets/leaf_model.tflite) was trained with Keras and exported to
 * TFLite. It expects a float32 tensor [1, 192, 192, 3] with pixel values in
 * [0, 255] (EfficientNet normalises internally), and returns [1, 15] softmax
 * probabilities in the same order as assets/labels.txt.
 *
 * Nothing here uses the network - the model is bundled in the APK.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val MODEL_FILE = "leaf_model.tflite"
        private const val LABELS_FILE = "labels.txt"
        private const val INPUT_SIZE = 192      // must match the exported model
        private const val TOP_K = 3
    }

    private lateinit var interpreter: Interpreter
    private lateinit var labels: List<String>
    private lateinit var imageView: ImageView
    private lateinit var resultText: TextView

    /** Lets the user pick a photo from the gallery (no permission required). */
    private val pickImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        uri ?: return@registerForActivityResult
        val bitmap = contentResolver.openInputStream(uri)?.use(BitmapFactory::decodeStream)
        if (bitmap == null) {
            resultText.text = "Could not read that image."
            return@registerForActivityResult
        }
        imageView.setImageBitmap(bitmap)
        runInference(bitmap)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        resultText = findViewById(R.id.resultText)
        findViewById<Button>(R.id.pickButton).setOnClickListener {
            pickImage.launch("image/*")
        }

        interpreter = Interpreter(
            loadModelFile(MODEL_FILE),
            Interpreter.Options().apply { setNumThreads(4) }
        )
        labels = assets.open(LABELS_FILE).bufferedReader()
            .readLines()
            .filter { it.isNotBlank() }

        resultText.text = getString(R.string.hint, labels.size)
    }

    /** Memory-map the model straight out of the APK assets (needs noCompress). */
    private fun loadModelFile(name: String): ByteBuffer {
        assets.openFd(name).use { fd ->
            FileInputStream(fd.fileDescriptor).use { stream ->
                return stream.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    fd.startOffset,
                    fd.declaredLength
                )
            }
        }
    }

    /**
     * Resize the bitmap to the model input and pack it as float32 RGB.
     * We deliberately keep 0..255 (do NOT divide by 255).
     */
    private fun bitmapToInput(bitmap: Bitmap): ByteBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val buffer = ByteBuffer
            .allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
            .order(ByteOrder.nativeOrder())

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (p in pixels) {
            buffer.putFloat(((p shr 16) and 0xFF).toFloat()) // R
            buffer.putFloat(((p shr 8) and 0xFF).toFloat())  // G
            buffer.putFloat((p and 0xFF).toFloat())          // B
        }
        buffer.rewind()
        return buffer
    }

    private fun runInference(bitmap: Bitmap) {
        resultText.text = getString(R.string.running)

        // Inference off the UI thread so the app stays responsive.
        Thread {
            val input = bitmapToInput(bitmap)
            val output = Array(1) { FloatArray(labels.size) }

            val started = SystemClock.elapsedRealtime()
            interpreter.run(input, output)
            val elapsed = SystemClock.elapsedRealtime() - started

            val probs = output[0]
            val top = probs.indices.sortedByDescending { probs[it] }.take(TOP_K)

            val sb = StringBuilder()
            top.forEachIndexed { rank, idx ->
                val name = labels[idx].replace('_', ' ')
                val pct = probs[idx] * 100f
                sb.append(
                    String.format(Locale.US, "%d. %s  %.1f%%\n", rank + 1, name, pct)
                )
            }
            sb.append("\n")
            sb.append(getString(R.string.timing, elapsed))

            runOnUiThread { resultText.text = sb.toString() }
        }.start()
    }

    override fun onDestroy() {
        interpreter.close()
        super.onDestroy()
    }
}
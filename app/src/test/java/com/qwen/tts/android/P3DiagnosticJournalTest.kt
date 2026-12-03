package com.qwen.tts.android

import com.qwen.tts.studio.p3.P3DiagnosticJournal
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class P3DiagnosticJournalTest {
    @Test
    fun appendsCredentialFreeTaskEventsAsJsonLines() {
        val root = Files.createTempDirectory("p3-journal-test-").toFile()
        try {
            val journal = P3DiagnosticJournal(root)
            journal.append(JSONObject()
                .put("event", "FAILED")
                .put("task_id", "task-1")
                .put("reference_audio_sha256", "a".repeat(64)))
            val lines = File(root, "tasks.jsonl").readLines()
            assertEquals(1, lines.size)
            val record = JSONObject(lines.single())
            assertEquals("FAILED", record.getString("event"))
            assertEquals("task-1", record.getString("task_id"))
            assertEquals(64, record.getString("reference_audio_sha256").length)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun rotatesJournalAtBoundedSize() {
        val root = Files.createTempDirectory("p3-journal-rotation-").toFile()
        try {
            val journal = P3DiagnosticJournal(root)
            repeat(3) { index ->
                journal.append(JSONObject()
                    .put("event", "TEST")
                    .put("index", index)
                    .put("payload", "x".repeat(900_000)))
            }
            assertTrue(File(root, "tasks.previous.jsonl").isFile)
            assertTrue(File(root, "tasks.jsonl").isFile)
            assertTrue(File(root, "tasks.jsonl").length() < 2L * 1024L * 1024L)
        } finally {
            root.deleteRecursively()
        }
    }
}

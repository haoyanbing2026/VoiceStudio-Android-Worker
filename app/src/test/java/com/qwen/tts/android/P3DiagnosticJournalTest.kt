package com.qwen.tts.android

import com.qwen.tts.studio.p3.P3DiagnosticJournal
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
            journal.appendJson("""{"event":"FAILED","task_id":"task-1","reference_audio_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}""")
            val lines = File(root, "tasks.jsonl").readLines()
            assertEquals(1, lines.size)
            assertTrue(lines.single().contains("\"event\":\"FAILED\""))
            assertTrue(lines.single().contains("\"task_id\":\"task-1\""))
            assertTrue(lines.single().contains("\"reference_audio_sha256\":"))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun rotatesJournalAtBoundedSize() {
        val root = Files.createTempDirectory("p3-journal-rotation-").toFile()
        try {
            val journal = P3DiagnosticJournal(root)
            val payload = "x".repeat(900_000)
            repeat(3) { index ->
                journal.appendJson("""{"event":"TEST","index":$index,"payload":"$payload"}""")
            }
            assertTrue(File(root, "tasks.previous.jsonl").isFile)
            assertTrue(File(root, "tasks.jsonl").isFile)
            assertTrue(File(root, "tasks.jsonl").length() < 2L * 1024L * 1024L)
        } finally {
            root.deleteRecursively()
        }
    }
}

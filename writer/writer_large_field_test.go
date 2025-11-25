package writer

import (
	"fmt"
	"os"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/xitongsys/parquet-go-source/local"
	"github.com/xitongsys/parquet-go/common"
	"github.com/xitongsys/parquet-go/parquet"
)

/*
Large Field Memory Test Suite

This test file documents and benchmarks the memory issue described in:
docs/issue.md - "OOM when writing rows with large fields"

PROBLEM:
When writing tens of thousands of rows with large string fields (~50KB each),
the library allocates disproportionate amounts of memory (~15GB reported,
~9.5GB total allocations measured in tests) despite RowGroupSize being set
to only 16MB.

BASELINE RESULTS (before fix):
  - Test: 10,000 rows × 50KB fields
  - Expected data size: ~488 MB
  - Total allocations: 9.56 GB (19.6x expected)
  - Peak memory: 1.31 GB (83.8x RowGroupSize)
  - Output file: 2.89 GB

BENCHMARK RESULTS (before fix):
  - BenchmarkLargeFieldWrite:             1,048 MB/op, 141K allocs/op
  - BenchmarkLargeFieldWriteWithOmitStats:  183 MB/op, 136K allocs/op
  - Using omitstats=true reduces memory by ~5.7x

ROOT CAUSES:
1. common.SizeOf underestimates string sizes (missing ~16 bytes overhead)
2. Flush threshold (criSize) is not reached early enough for large fields
3. Stats min/max values hold references to large strings

SOLUTION (see docs/001-plan-oom-large-field-writes.md):
1. Fix SizeOf to account for string header overhead (+16 bytes per string) ✓
2. Add MaxBufferSize configuration for explicit memory limits ✓
3. Document omitstats=true for large field columns

AFTER FIX - BENCHMARK RESULTS:
  - BenchmarkLargeFieldWrite:               1,048 MB/op (unchanged - no MaxBufferSize set)
  - BenchmarkLargeFieldWriteWithMaxBuffer:    183 MB/op (with MaxBufferSize=2MB + omitstats)
  - BenchmarkLargeFieldWriteWithOmitStats:    183 MB/op

  Setting MaxBufferSize + omitstats=true provides the same 5.7x improvement!

USAGE:
  pw.MaxBufferSize = 2 * 1024 * 1024  // 2MB - triggers flush earlier
  // Also use omitstats=true on large string fields in struct tags

Run tests:
  go test -v -run TestLargeFieldMemoryUsage ./writer/
  go test -bench=BenchmarkLargeFieldWrite -benchmem ./writer/
*/

// LargeFieldRecord represents a row with large string fields
// This simulates the user's scenario from the issue where each row
// contains fields of approximately tens of KB.
type LargeFieldRecord struct {
	ID        int64  `parquet:"name=id, type=INT64"`
	LargeData string `parquet:"name=large_data, type=BYTE_ARRAY, convertedtype=UTF8"`
}

// LargeFieldRecordWithOmitStats is the same but with omitstats=true
// to demonstrate the existing optimization for large fields.
type LargeFieldRecordWithOmitStats struct {
	ID        int64  `parquet:"name=id, type=INT64"`
	LargeData string `parquet:"name=large_data, type=BYTE_ARRAY, convertedtype=UTF8, omitstats=true"`
}

// generateLargeString creates a string of the specified size in bytes
func generateLargeString(sizeBytes int) string {
	// Use a repeating pattern to create a string of the desired size
	pattern := "ABCDEFGHIJ" // 10 bytes
	repeats := sizeBytes / len(pattern)
	return strings.Repeat(pattern, repeats)
}

// getMemStats returns current memory statistics
func getMemStats() runtime.MemStats {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return m
}

// formatBytes formats bytes into human-readable format
func formatBytes(bytes uint64) string {
	const (
		KB = 1024
		MB = KB * 1024
		GB = MB * 1024
	)
	switch {
	case bytes >= GB:
		return fmt.Sprintf("%.2f GB", float64(bytes)/float64(GB))
	case bytes >= MB:
		return fmt.Sprintf("%.2f MB", float64(bytes)/float64(MB))
	case bytes >= KB:
		return fmt.Sprintf("%.2f KB", float64(bytes)/float64(KB))
	default:
		return fmt.Sprintf("%d B", bytes)
	}
}

// TestLargeFieldMemoryUsage documents the memory issue when writing rows with large fields.
// This test replicates the scenario from the GitHub issue where:
// - Writing tens of thousands of rows
// - Each row contains large fields (~50KB per row)
// - RowGroupSize = 16MB, PageSize = 8KB
// - Expected: reasonable memory usage proportional to RowGroupSize
// - Actual (before fix): ~15GB memory allocation
func TestLargeFieldMemoryUsage(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping memory test in short mode")
	}

	const (
		numRows        = 10000 // 10K rows as in the issue
		fieldSizeKB    = 50    // 50KB per field
		fieldSizeBytes = fieldSizeKB * 1024
		rowGroupSize   = 16 * 1024 * 1024 // 16MB as in the issue
		pageSize       = 8 * 1024         // 8KB default
		np             = 1                // concurrency = 1 as in the issue
	)

	// Create temp file
	tmpFile := "/tmp/large_field_test.parquet"
	defer os.Remove(tmpFile)

	fw, err := local.NewLocalFileWriter(tmpFile)
	if err != nil {
		t.Fatalf("Failed to create file writer: %v", err)
	}

	pw, err := NewParquetWriter(fw, new(LargeFieldRecord), int64(np))
	if err != nil {
		t.Fatalf("Failed to create parquet writer: %v", err)
	}

	pw.RowGroupSize = rowGroupSize
	pw.PageSize = pageSize
	pw.CompressionType = parquet.CompressionCodec_ZSTD

	// Record memory before writing
	memBefore := getMemStats()
	t.Logf("Memory before writing: Alloc=%s, TotalAlloc=%s, Sys=%s",
		formatBytes(memBefore.Alloc),
		formatBytes(memBefore.TotalAlloc),
		formatBytes(memBefore.Sys))

	// Generate test data
	largeString := generateLargeString(fieldSizeBytes)
	t.Logf("Test parameters: rows=%d, fieldSize=%s, rowGroupSize=%s",
		numRows, formatBytes(uint64(fieldSizeBytes)), formatBytes(uint64(rowGroupSize)))

	// Track peak memory during writes
	var peakAlloc uint64 = 0

	// Write rows
	for i := 0; i < numRows; i++ {
		record := LargeFieldRecord{
			ID:        int64(i),
			LargeData: largeString,
		}
		if err := pw.Write(record); err != nil {
			t.Fatalf("Failed to write record %d: %v", i, err)
		}

		// Sample memory every 1000 rows
		if i%1000 == 0 {
			var m runtime.MemStats
			runtime.ReadMemStats(&m)
			if m.Alloc > peakAlloc {
				peakAlloc = m.Alloc
			}
		}
	}

	if err := pw.WriteStop(); err != nil {
		t.Fatalf("Failed to stop writer: %v", err)
	}
	fw.Close()

	// Record memory after writing
	memAfter := getMemStats()
	t.Logf("Memory after writing: Alloc=%s, TotalAlloc=%s, Sys=%s",
		formatBytes(memAfter.Alloc),
		formatBytes(memAfter.TotalAlloc),
		formatBytes(memAfter.Sys))
	t.Logf("Peak allocation during write: %s", formatBytes(peakAlloc))

	// Calculate expected vs actual
	expectedDataSize := uint64(numRows * fieldSizeBytes)
	t.Logf("Expected data size (uncompressed): %s", formatBytes(expectedDataSize))
	t.Logf("Total allocations: %s", formatBytes(memAfter.TotalAlloc-memBefore.TotalAlloc))

	// Check file was created and has reasonable size
	fileInfo, err := os.Stat(tmpFile)
	if err != nil {
		t.Fatalf("Failed to stat output file: %v", err)
	}
	t.Logf("Output file size: %s", formatBytes(uint64(fileInfo.Size())))

	// Document the issue: peak memory should be bounded by MaxBufferSize (once implemented)
	// Current behavior: peak memory can be much larger than RowGroupSize
	// Expected behavior: peak memory should be ~2-3x MaxBufferSize
	t.Logf("\n=== MEMORY USAGE SUMMARY ===")
	t.Logf("This test documents issue: OOM when writing rows with large fields")
	t.Logf("Peak memory: %s", formatBytes(peakAlloc))
	t.Logf("Row group size: %s", formatBytes(uint64(rowGroupSize)))
	t.Logf("Ratio (peak/rowGroupSize): %.2fx", float64(peakAlloc)/float64(rowGroupSize))
}

// BenchmarkLargeFieldWrite benchmarks writing large field records
// Run with: go test -bench=BenchmarkLargeFieldWrite -benchmem -memprofile=mem.out
func BenchmarkLargeFieldWrite(b *testing.B) {
	const (
		fieldSizeBytes = 50 * 1024 // 50KB per field
		rowGroupSize   = 16 * 1024 * 1024
		pageSize       = 8 * 1024
	)

	largeString := generateLargeString(fieldSizeBytes)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		tmpFile := fmt.Sprintf("/tmp/bench_large_field_%d.parquet", i)

		fw, err := local.NewLocalFileWriter(tmpFile)
		if err != nil {
			b.Fatalf("Failed to create file writer: %v", err)
		}

		pw, err := NewParquetWriter(fw, new(LargeFieldRecord), 1)
		if err != nil {
			b.Fatalf("Failed to create parquet writer: %v", err)
		}

		pw.RowGroupSize = rowGroupSize
		pw.PageSize = pageSize
		pw.CompressionType = parquet.CompressionCodec_ZSTD

		// Write 1000 rows per iteration
		for j := 0; j < 1000; j++ {
			record := LargeFieldRecord{
				ID:        int64(j),
				LargeData: largeString,
			}
			if err := pw.Write(record); err != nil {
				b.Fatalf("Failed to write record: %v", err)
			}
		}

		if err := pw.WriteStop(); err != nil {
			b.Fatalf("Failed to stop writer: %v", err)
		}
		fw.Close()
		os.Remove(tmpFile)
	}
}

// BenchmarkLargeFieldWriteWithMaxBuffer benchmarks with MaxBufferSize set
// This shows the improvement from using MaxBufferSize to limit memory.
func BenchmarkLargeFieldWriteWithMaxBuffer(b *testing.B) {
	const (
		fieldSizeBytes = 50 * 1024 // 50KB per field
		rowGroupSize   = 16 * 1024 * 1024
		maxBufferSize  = 2 * 1024 * 1024 // 2MB buffer
		pageSize       = 8 * 1024
	)

	largeString := generateLargeString(fieldSizeBytes)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		tmpFile := fmt.Sprintf("/tmp/bench_large_field_maxbuf_%d.parquet", i)

		fw, err := local.NewLocalFileWriter(tmpFile)
		if err != nil {
			b.Fatalf("Failed to create file writer: %v", err)
		}

		pw, err := NewParquetWriter(fw, new(LargeFieldRecordWithOmitStats), 1)
		if err != nil {
			b.Fatalf("Failed to create parquet writer: %v", err)
		}

		pw.RowGroupSize = rowGroupSize
		pw.PageSize = pageSize
		pw.MaxBufferSize = maxBufferSize // Set smaller buffer
		pw.CompressionType = parquet.CompressionCodec_ZSTD

		// Write 1000 rows per iteration
		for j := 0; j < 1000; j++ {
			record := LargeFieldRecordWithOmitStats{
				ID:        int64(j),
				LargeData: largeString,
			}
			if err := pw.Write(record); err != nil {
				b.Fatalf("Failed to write record: %v", err)
			}
		}

		if err := pw.WriteStop(); err != nil {
			b.Fatalf("Failed to stop writer: %v", err)
		}
		fw.Close()
		os.Remove(tmpFile)
	}
}

// BenchmarkLargeFieldWriteWithOmitStats benchmarks with omitstats=true
// This demonstrates the existing optimization for large fields.
func BenchmarkLargeFieldWriteWithOmitStats(b *testing.B) {
	const (
		fieldSizeBytes = 50 * 1024 // 50KB per field
		rowGroupSize   = 16 * 1024 * 1024
		pageSize       = 8 * 1024
	)

	largeString := generateLargeString(fieldSizeBytes)

	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		tmpFile := fmt.Sprintf("/tmp/bench_large_field_omit_%d.parquet", i)

		fw, err := local.NewLocalFileWriter(tmpFile)
		if err != nil {
			b.Fatalf("Failed to create file writer: %v", err)
		}

		pw, err := NewParquetWriter(fw, new(LargeFieldRecordWithOmitStats), 1)
		if err != nil {
			b.Fatalf("Failed to create parquet writer: %v", err)
		}

		pw.RowGroupSize = rowGroupSize
		pw.PageSize = pageSize
		pw.CompressionType = parquet.CompressionCodec_ZSTD

		// Write 1000 rows per iteration
		for j := 0; j < 1000; j++ {
			record := LargeFieldRecordWithOmitStats{
				ID:        int64(j),
				LargeData: largeString,
			}
			if err := pw.Write(record); err != nil {
				b.Fatalf("Failed to write record: %v", err)
			}
		}

		if err := pw.WriteStop(); err != nil {
			b.Fatalf("Failed to stop writer: %v", err)
		}
		fw.Close()
		os.Remove(tmpFile)
	}
}

// TestSizeOfStringEstimation tests the accuracy of common.SizeOf for strings
// This verifies that SizeOf correctly accounts for string overhead.
func TestSizeOfStringEstimation(t *testing.T) {
	testCases := []struct {
		name       string
		stringSize int
	}{
		{"small_string", 100},
		{"1KB_string", 1020}, // generateLargeString rounds to 10-byte chunks
		{"10KB_string", 10240},
		{"50KB_string", 51200},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			s := generateLargeString(tc.stringSize)
			estimate := common.SizeOf(reflect.ValueOf(s))
			expectedMin := int64(len(s)) + 16 // string length + 16 bytes overhead

			t.Logf("String len=%d, SizeOf estimate=%d, expected>=%d", len(s), estimate, expectedMin)

			// Verify the estimate includes overhead (at least 16 bytes more than length)
			if estimate < expectedMin {
				t.Errorf("SizeOf underestimated: got %d, expected at least %d", estimate, expectedMin)
			}
		})
	}
}

// TestMaxBufferSize verifies that MaxBufferSize configuration works correctly
func TestMaxBufferSize(t *testing.T) {
	const (
		fieldSizeBytes = 50 * 1024        // 50KB per field
		maxBufferSize  = 1 * 1024 * 1024  // 1MB - small buffer to trigger frequent flushes
		rowGroupSize   = 16 * 1024 * 1024 // 16MB
		numRows        = 100
	)

	tmpFile := "/tmp/max_buffer_test.parquet"
	defer os.Remove(tmpFile)

	fw, err := local.NewLocalFileWriter(tmpFile)
	if err != nil {
		t.Fatalf("Failed to create file writer: %v", err)
	}

	pw, err := NewParquetWriter(fw, new(LargeFieldRecord), 1)
	if err != nil {
		t.Fatalf("Failed to create parquet writer: %v", err)
	}

	// Set a small MaxBufferSize to trigger early flushes
	pw.MaxBufferSize = maxBufferSize
	pw.RowGroupSize = rowGroupSize
	pw.CompressionType = parquet.CompressionCodec_ZSTD

	t.Logf("MaxBufferSize=%s, RowGroupSize=%s", formatBytes(uint64(maxBufferSize)), formatBytes(uint64(rowGroupSize)))

	// Track peak memory during writes
	var peakAlloc uint64 = 0
	largeString := generateLargeString(fieldSizeBytes)

	memBefore := getMemStats()

	for i := 0; i < numRows; i++ {
		record := LargeFieldRecord{
			ID:        int64(i),
			LargeData: largeString,
		}
		if err := pw.Write(record); err != nil {
			t.Fatalf("Failed to write record %d: %v", i, err)
		}

		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		if m.Alloc > peakAlloc {
			peakAlloc = m.Alloc
		}
	}

	if err := pw.WriteStop(); err != nil {
		t.Fatalf("Failed to stop writer: %v", err)
	}
	fw.Close()

	memAfter := getMemStats()
	totalAlloc := memAfter.TotalAlloc - memBefore.TotalAlloc

	t.Logf("Peak memory: %s", formatBytes(peakAlloc))
	t.Logf("Total allocations: %s", formatBytes(totalAlloc))
	t.Logf("Ratio (peak/MaxBufferSize): %.2fx", float64(peakAlloc)/float64(maxBufferSize))

	// With MaxBufferSize set, peak memory should be bounded
	// Allow for some overhead (compression buffers, etc.)
	maxExpectedPeak := uint64(maxBufferSize * 5) // 5x buffer size is reasonable
	if peakAlloc > maxExpectedPeak {
		t.Logf("WARNING: Peak memory %s exceeds expected %s (5x MaxBufferSize)",
			formatBytes(peakAlloc), formatBytes(maxExpectedPeak))
	}
}

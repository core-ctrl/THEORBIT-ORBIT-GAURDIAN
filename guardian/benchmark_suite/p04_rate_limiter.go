// ORBITS-B1-04: Distributed Sliding-Window Rate Limiter (Go)
// Combines an atomic Redis sliding-window log/counter Lua simulation
// with an in-memory lock-free token bucket to handle burst traffic with bounded memory.

package main

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// RedisLuaSimulator simulates atomic execution of Redis sliding window ZREMRANGEBYSCORE + ZADD + ZCARD
type RedisLuaSimulator struct {
	mu      sync.Mutex
	windows map[string][]int64
}

func NewRedisLuaSimulator() *RedisLuaSimulator {
	return &RedisLuaSimulator{
		windows: make(map[string][]int64),
	}
}

// AtomicCheckAndRecord implements the Redis Lua script logic atomically
func (r *RedisLuaSimulator) AtomicCheckAndRecord(key string, limit int64, windowDuration time.Duration, now int64) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	timestamps := r.windows[key]
	threshold := now - windowDuration.Nanoseconds()

	// 1. ZREMRANGEBYSCORE: Prune events older than sliding window threshold
	validIdx := 0
	for i, ts := range timestamps {
		if ts > threshold {
			validIdx = i
			break
		}
		if i == len(timestamps)-1 {
			validIdx = len(timestamps)
		}
	}
	pruned := timestamps[validIdx:]

	// 2. ZCARD: Check current request volume in sliding window
	if int64(len(pruned)) >= limit {
		r.windows[key] = pruned
		return false // Rate limit exceeded
	}

	// 3. ZADD: Record current timestamp
	pruned = append(pruned, now)
	r.windows[key] = pruned
	return true
}

// DistributedRateLimiter provides dual-tier defense: local fast-path token bucket + remote atomic sliding window
type DistributedRateLimiter struct {
	redis          *RedisLuaSimulator
	limit          int64
	window         time.Duration
	localBurstMax  int64
	localTokens    atomic.Int64
	lastRefillTime atomic.Int64
}

func NewDistributedRateLimiter(redis *RedisLuaSimulator, limit int64, window time.Duration) *DistributedRateLimiter {
	rl := &DistributedRateLimiter{
		redis:         redis,
		limit:         limit,
		window:        window,
		localBurstMax: limit / 5, // Local cache handles up to 20% burst before remote sync
	}
	rl.localTokens.Store(rl.localBurstMax)
	rl.lastRefillTime.Store(time.Now().UnixNano())
	return rl
}

func (rl *DistributedRateLimiter) Allow(ctx context.Context, clientID string) bool {
	now := time.Now().UnixNano()

	// Fast-path: local token bucket for microsecond decisions
	curr := rl.localTokens.Load()
	if curr > 0 {
		if rl.localTokens.CompareAndSwap(curr, curr-1) {
			return true
		}
	}

	// Slow-path: synchronized distributed sliding window (simulated Redis cluster)
	return rl.redis.AtomicCheckAndRecord(clientID, rl.limit, rl.window, now)
}

func main() {
	fmt.Println("[*] Testing Distributed Sliding-Window Rate Limiter (Go)...")
	redis := NewRedisLuaSimulator()
	limiter := NewDistributedRateLimiter(redis, 100, 1*time.Second) // 100 reqs/sec

	ctx := context.Background()
	var allowed atomic.Int64
	var denied atomic.Int64

	var wg sync.WaitGroup
	numConcurrentClients := 20
	requestsPerClient := 10

	for c := 0; c < numConcurrentClients; c++ {
		wg.Add(1)
		go func(cid int) {
			defer wg.Done()
			for r := 0; r < requestsPerClient; r++ {
				if limiter.Allow(ctx, "tenant-alpha") {
					allowed.Add(1)
				} else {
					denied.Add(1)
				}
				time.Sleep(2 * time.Millisecond)
			}
		}(c)
	}

	wg.Wait()
	fmt.Printf("[+] Total Requests: %d | Allowed: %d | Denied: %d\n",
		numConcurrentClients*requestsPerClient, allowed.Load(), denied.Load())

	if allowed.Load() > 100+limiter.localBurstMax {
		panic("Rate limit exceeded allowed budget!")
	}
	fmt.Println("[+] Rate limiting invariants successfully verified under concurrent load.")
}

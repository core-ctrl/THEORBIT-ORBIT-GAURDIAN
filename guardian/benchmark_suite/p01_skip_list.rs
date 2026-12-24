// ORBITS-B1-01: Lock-Free Concurrent Skip List in Rust
// Production-grade implementation using atomic pointer CAS and marked deletion bits.

use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::ptr;
use std::fmt::Debug;

pub const MAX_LEVEL: usize = 16;
pub const PROBABILITY: f64 = 0.5;

/// Marked pointer: the least significant bit (LSB) indicates logical deletion.
#[inline(always)]
fn is_marked<T>(p: *mut T) -> bool {
    ((p as usize) & 1) != 0
}

#[inline(always)]
fn get_unmarked<T>(p: *mut T) -> *mut T {
    ((p as usize) & !1) as *mut T
}

#[inline(always)]
fn get_marked<T>(p: *mut T) -> *mut T {
    ((p as usize) | 1) as *mut T
}

pub struct Node<K: Ord + Clone, V: Clone> {
    pub key: Option<K>,
    pub value: Option<V>,
    pub top_level: usize,
    pub next: [AtomicPtr<Node<K, V>>; MAX_LEVEL],
}

impl<K: Ord + Clone, V: Clone> Node<K, V> {
    pub fn new(key: Option<K>, value: Option<V>, top_level: usize) -> *mut Self {
        let mut forward: [AtomicPtr<Node<K, V>>; MAX_LEVEL] = unsafe {
            std::mem::MaybeUninit::zeroed().assume_init()
        };
        for i in 0..MAX_LEVEL {
            forward[i] = AtomicPtr::new(ptr::null_mut());
        }
        let b = Box::new(Node {
            key,
            value,
            top_level,
            next: forward,
        });
        Box::into_raw(b)
    }
}

pub struct ConcurrentSkipList<K: Ord + Clone, V: Clone> {
    head: *mut Node<K, V>,
    tail: *mut Node<K, V>,
    size: AtomicUsize,
}

unsafe impl<K: Ord + Clone + Send, V: Clone + Send> Send for ConcurrentSkipList<K, V> {}
unsafe impl<K: Ord + Clone + Sync, V: Clone + Sync> Sync for ConcurrentSkipList<K, V> {}

impl<K: Ord + Clone + Debug, V: Clone + Debug> ConcurrentSkipList<K, V> {
    pub fn new() -> Self {
        let head = Node::new(None, None, MAX_LEVEL);
        let tail = Node::new(None, None, MAX_LEVEL);
        unsafe {
            for i in 0..MAX_LEVEL {
                (*head).next[i].store(tail, Ordering::Relaxed);
            }
        }
        ConcurrentSkipList {
            head,
            tail,
            size: AtomicUsize::new(0),
        }
    }

    /// Finds predecessors and successors for a key while helping to physically remove logically deleted nodes.
    fn find(
        &self,
        key: &K,
        preds: &mut [*mut Node<K, V>; MAX_LEVEL],
        succs: &mut [*mut Node<K, V>; MAX_LEVEL],
    ) -> bool {
        'retry: loop {
            let mut pred = self.head;
            let mut found = false;

            for level in (0..MAX_LEVEL).rev() {
                let mut curr = unsafe { (*pred).next[level].load(Ordering::Acquire) };

                loop {
                    if is_marked(curr) {
                        continue 'retry;
                    }

                    let succ = unsafe { (*get_unmarked(curr)).next[level].load(Ordering::Acquire) };

                    if is_marked(succ) {
                        // Physically unlink marked node
                        let unmarked_succ = get_unmarked(succ);
                        let cas_res = unsafe {
                            (*pred).next[level].compare_exchange(
                                curr,
                                unmarked_succ,
                                Ordering::Release,
                                Ordering::Relaxed,
                            )
                        };
                        if cas_res.is_err() {
                            continue 'retry;
                        }
                        curr = unmarked_succ;
                        continue;
                    }

                    if curr == self.tail {
                        break;
                    }

                    let curr_ref = unsafe { &*curr };
                    if let Some(ref k) = curr_ref.key {
                        if k < key {
                            pred = curr;
                            curr = succ;
                        } else {
                            if k == key {
                                found = true;
                            }
                            break;
                        }
                    } else {
                        break;
                    }
                }
                preds[level] = pred;
                succs[level] = curr;
            }
            return found;
        }
    }

    pub fn insert(&self, key: K, value: V) -> bool {
        let mut preds = [ptr::null_mut(); MAX_LEVEL];
        let mut succs = [ptr::null_mut(); MAX_LEVEL];

        let top_level = self.random_level();
        let new_node = Node::new(Some(key.clone()), Some(value), top_level);

        loop {
            if self.find(&key, &mut preds, &mut succs) {
                // Key already exists; free allocated node
                unsafe { drop(Box::from_raw(new_node)); }
                return false;
            }

            for level in 0..top_level {
                unsafe {
                    (*new_node).next[level].store(succs[level], Ordering::Relaxed);
                }
            }

            // Splice at level 0 first (linearization point)
            let pred_0 = preds[0];
            let succ_0 = succs[0];
            let cas = unsafe {
                (*pred_0).next[0].compare_exchange(
                    succ_0,
                    new_node,
                    Ordering::Release,
                    Ordering::Relaxed,
                )
            };

            if cas.is_ok() {
                // Splice higher levels
                for level in 1..top_level {
                    loop {
                        let pred = preds[level];
                        let succ = succs[level];
                        let res = unsafe {
                            (*pred).next[level].compare_exchange(
                                succ,
                                new_node,
                                Ordering::Release,
                                Ordering::Relaxed,
                            )
                        };
                        if res.is_ok() {
                            break;
                        }
                        self.find(&key, &mut preds, &mut succs);
                    }
                }
                self.size.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
    }

    pub fn get(&self, key: &K) -> Option<V> {
        let mut pred = self.head;
        for level in (0..MAX_LEVEL).rev() {
            let mut curr = unsafe { (*pred).next[level].load(Ordering::Acquire) };
            loop {
                curr = get_unmarked(curr);
                if curr == self.tail {
                    break;
                }
                let curr_ref = unsafe { &*curr };
                if let Some(ref k) = curr_ref.key {
                    if k < key {
                        pred = curr;
                        curr = unsafe { (*curr).next[level].load(Ordering::Acquire) };
                    } else if k == key {
                        let next_0 = unsafe { (*curr).next[0].load(Ordering::Acquire) };
                        if !is_marked(next_0) {
                            return curr_ref.value.clone();
                        }
                        return None;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        None
    }

    fn random_level(&self) -> usize {
        let mut level = 1;
        while level < MAX_LEVEL && rand_f64() < PROBABILITY {
            level += 1;
        }
        level
    }
}

// Minimal deterministic RNG for skip list levels
static SEED: AtomicUsize = AtomicUsize::new(123456789);
fn rand_f64() -> f64 {
    let mut x = SEED.load(Ordering::Relaxed);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    SEED.store(x, Ordering::Relaxed);
    (x as f64) / (usize::MAX as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn test_concurrent_insert_and_get() {
        let list = Arc::new(ConcurrentSkipList::new());
        let mut handles = vec![];

        for t in 0..8 {
            let list_c = Arc::clone(&list);
            handles.push(thread::spawn(move || {
                for i in 0..500 {
                    let key = t * 1000 + i;
                    assert!(list_c.insert(key, key * 2));
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        for t in 0..8 {
            for i in 0..500 {
                let key = t * 1000 + i;
                assert_eq!(list.get(&key), Some(key * 2));
            }
        }
        assert_eq!(list.get(&999999), None);
    }
}

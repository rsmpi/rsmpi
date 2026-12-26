use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicIsize, Ordering},
};

use mpi::{datatype::UserDatatype, traits::*};

const LEN: usize = 1021;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Msg([u64; LEN]);

unsafe impl Equivalence for Msg {
    type Out = UserDatatype;

    fn equivalent_datatype() -> Self::Out {
        UserDatatype::contiguous(LEN as i32, &u64::equivalent_datatype())
    }
}

static LIVE_BUFFERS: AtomicIsize = AtomicIsize::new(0);

/// Tracks the number of live allocations that have the layout of `Msg`.
struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout == Layout::new::<Msg>() {
            LIVE_BUFFERS.fetch_add(1, Ordering::SeqCst);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout == Layout::new::<Msg>() {
            LIVE_BUFFERS.fetch_sub(1, Ordering::SeqCst);
        }
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// This tests that the buffer owned by a `ReceiveFuture` is freed once the message is received.
#[test]
fn receive_future_frees_buffer() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let this_process = world.this_process();
    let msg = Msg([42; LEN]);

    let future = this_process.immediate_receive::<Msg>();
    assert_eq!(LIVE_BUFFERS.load(Ordering::SeqCst), 1);
    this_process.send(&msg);
    assert_eq!(future.get().0, msg);
    assert_eq!(LIVE_BUFFERS.load(Ordering::SeqCst), 0);

    let mut future = this_process.immediate_receive::<Msg>();
    assert_eq!(LIVE_BUFFERS.load(Ordering::SeqCst), 1);
    this_process.send(&msg);
    let received = loop {
        match future.r#try() {
            Ok((received, _)) => break received,
            Err(unfinished) => future = unfinished,
        }
    };
    assert_eq!(received, msg);
    assert_eq!(LIVE_BUFFERS.load(Ordering::SeqCst), 0);
}

//! Keeps Windows from slowing the process down.
//!
//! Windows treats a process whose window is not in the foreground as
//! background work: it may lower its clock speed and, on processors with
//! performance and efficiency cores, move it to the slow ones. A node spends
//! its life in a background window, so it asks to be left at full speed.

/// Opts this process out of power throttling. Best effort: does nothing on
/// other systems or when Windows refuses.
pub fn run_at_full_speed() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        #[repr(C)]
        struct PowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        const PROCESS_POWER_THROTTLING: i32 = 4;
        const EXECUTION_SPEED: u32 = 0x1;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn SetProcessInformation(
                process: *mut c_void,
                class: i32,
                information: *const c_void,
                size: u32,
            ) -> i32;
        }

        // Taking control of execution speed with the state bit clear means
        // "never throttle", whatever the window's state.
        let state = PowerThrottlingState {
            version: 1,
            control_mask: EXECUTION_SPEED,
            state_mask: 0,
        };
        // SAFETY: the pointer and size describe `state`, which outlives the
        // call; the pseudo handle from GetCurrentProcess is always valid.
        let ok = unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&raw const state).cast(),
                size_of::<PowerThrottlingState>() as u32,
            )
        };
        if ok == 0 {
            tracing::debug!("Windows did not accept the power throttling opt-out");
        }
    }
}

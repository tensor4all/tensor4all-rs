use super::*;

#[test]
fn lane_scope_restores_depth_on_normal_exit_and_panic() {
    assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 0);

    let value = with_lane_scope(|| {
        assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 1);
        with_lane_scope(|| {
            assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 2);
            42
        })
    });
    assert_eq!(value, 42);
    assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 0);

    let panicked = std::panic::catch_unwind(|| {
        with_lane_scope(|| {
            assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 1);
            panic!("simulated lane callback panic");
        });
    });
    assert!(panicked.is_err());
    assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 0);
}

#[cfg(feature = "global-defaults")]
mod global_defaults_tests {
    use super::*;
    use crate::{
        context::{default_context, with_default_session},
        default_eager_ctx, with_default_backend,
    };

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(msg) = payload.downcast_ref::<String>() {
            msg.clone()
        } else if let Some(msg) = payload.downcast_ref::<&str>() {
            (*msg).to_owned()
        } else {
            String::new()
        }
    }

    #[test]
    fn global_backend_entries_panic_inside_lane_scope_and_recover_after_unwind() {
        let entries: [(&str, fn()); 5] = [
            ("with_default_backend", || {
                let _ = with_default_backend(|backend| backend.num_threads());
            }),
            ("with_default_session", || {
                let _ = with_default_session(|_engine| Ok(()));
            }),
            ("default_context().with_backend", || {
                let _ = default_context().with_backend(|backend| backend.num_threads());
            }),
            ("default_context().with_session", || {
                let _ = default_context().with_session(|_engine| ());
            }),
            ("default_context().begin_session", || {
                let _ = crate::default_cpu_execution_context().graph_cache_stats();
            }),
        ];

        for (name, call) in entries {
            let err = std::panic::catch_unwind(|| {
                with_lane_scope(call);
            })
            .expect_err("global backend entry must panic inside a lane scope");
            let msg = panic_message(err);
            assert!(
                msg.contains("lane worker thread"),
                "expected lane-thread message for {name}, got: {msg}"
            );
            assert!(
                msg.contains(name),
                "expected entry name `{name}` in message, got: {msg}"
            );
            assert!(
                msg.contains("*_on_session"),
                "expected `*_on_session` guidance for {name}, got: {msg}"
            );
            assert_eq!(
                LANE_SCOPE_DEPTH.with(Cell::get),
                0,
                "lane scope depth must be restored after panic in {name}"
            );
        }

        // `default_eager_ctx()` is lock-free by construction and stays allowed
        // inside a lane scope.
        let eager_in_lane = with_lane_scope(default_eager_ctx);
        assert!(eager_in_lane.is_ok());
        assert_eq!(LANE_SCOPE_DEPTH.with(Cell::get), 0);

        // Normal non-lane calls must still succeed after unwinding.
        assert!(with_default_backend(|backend| backend.num_threads()) >= 1);
        assert!(with_default_session(|_engine| Ok(7usize)).unwrap() == 7);
        assert!(default_eager_ctx().is_ok());
    }
}

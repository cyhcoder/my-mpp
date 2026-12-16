//! Ownership and shutdown of a single SDK client and its child.
use maapetit_hdr::BoundAgentClient;
use std::{
    thread,
    time::{Duration, Instant},
};

/// Every spawned process has an owner, even during a failed or cancelled handshake.
pub(crate) struct Process(std::process::Child);

impl Process {
    pub(crate) fn attach(
        mut child: std::process::Child,
    ) -> (
        Self,
        Option<std::process::ChildStdout>,
        Option<std::process::ChildStderr>,
    ) {
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        (Self(child), stdout, stderr)
    }

    pub(crate) fn status(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.0.try_wait()
    }

    /// The SDK cannot cancel connect(). The caller retains the child; the worker
    /// exclusively owns the client (including its bound resource) until FFI returns.
    pub(crate) fn handshake<T: Send + 'static>(
        self,
        runs: &tokio_util::task::TaskTracker,
        stop: &crate::StopSignal,
        connect: impl FnOnce() -> T + Send + 'static,
    ) -> Result<(Self, T), String> {
        use std::sync::mpsc::{sync_channel, RecvTimeoutError};

        if stop.requested() || runs.is_closed() {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }

        // Reservation admits one run and launches its agents sequentially.
        // Allow three cancelled calls to drain alongside the next connection,
        // without retaining unlimited native clients and loaded resources.
        static SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
        let slot = SLOTS.try_acquire().map_err(|_| {
            "Previous Agent connections are still shutting down; please retry shortly".to_owned()
        })?;
        let pending = runs.token();
        let (send, receive) = sync_channel(0);
        let signal = stop.clone();
        thread::Builder::new()
            .name("maa-agent-connect".into())
            .spawn(move || {
                let _pending = pending;
                if signal.requested() {
                    drop(connect);
                    return;
                }
                // No receiver after cancellation: drop any late result here,
                // before releasing the shutdown token or the admission slot.
                let _ = send.send((connect(), slot));
            })
            .map_err(|e| e.to_string())?;

        loop {
            let result = receive.recv_timeout(Duration::from_millis(40));
            if stop.requested() || runs.is_closed() {
                // Dropping self kills and reaps the child before the next run.
                return Err("MXU_PRE_ACTION_CANCELLED".into());
            }
            match result {
                Ok((value, _slot)) => return Ok((self, value)),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("Agent connection worker exited unexpectedly".into());
                }
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

struct Client(BoundAgentClient);

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.0.disconnect();
    }
}

/// Drop the SDK client before its process, including on partial startup failure.
pub(crate) struct Agent {
    client: Client,
    process: Process,
}

impl Agent {
    pub(crate) fn new(client: BoundAgentClient, process: Process) -> Self {
        Self {
            client: Client(client),
            process,
        }
    }

    fn disconnect(self) -> Process {
        drop(self.client);
        self.process
    }
}

/// All children share one grace period and participate in the host shutdown drain.
pub(crate) fn disconnect_agents(runs: &tokio_util::task::TaskTracker, agents: Vec<Agent>) {
    if agents.is_empty() {
        return;
    }
    let pending = runs.token();
    let mut children: Vec<_> = agents.into_iter().map(Agent::disconnect).collect();
    thread::spawn(move || {
        let _pending = pending;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            children.retain_mut(|child| matches!(child.0.try_wait(), Ok(None)));
            if children.is_empty() {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        drop(children);
    });
}

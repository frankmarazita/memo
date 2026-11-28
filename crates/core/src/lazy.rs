use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;

type Init<T> = Box<dyn Fn() -> Result<Arc<T>> + Send + Sync>;

/// A value created on first use. A failed initialisation is retried next time.
pub struct Lazy<T: ?Sized> {
    value: OnceLock<Arc<T>>,
    init: Mutex<Init<T>>,
}

impl<T: ?Sized> Lazy<T> {
    pub fn new(init: impl Fn() -> Result<Arc<T>> + Send + Sync + 'static) -> Self {
        Self {
            value: OnceLock::new(),
            init: Mutex::new(Box::new(init)),
        }
    }

    pub fn get(&self) -> Result<Arc<T>> {
        if let Some(value) = self.value.get() {
            return Ok(value.clone());
        }
        let init = self.init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = self.value.get() {
            return Ok(value.clone());
        }
        let value = init()?;
        Ok(self.value.get_or_init(|| value).clone())
    }

    pub fn is_loaded(&self) -> bool {
        self.value.get().is_some()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn initialises_once_and_retries_failures() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let lazy: Lazy<usize> = Lazy::new(move || {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                anyhow::bail!("first attempt fails")
            } else {
                Ok(Arc::new(n))
            }
        });
        assert!(lazy.get().is_err());
        assert!(!lazy.is_loaded());
        assert_eq!(*lazy.get().unwrap(), 1);
        assert_eq!(*lazy.get().unwrap(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}

use std::cell::RefCell;
use tract_onnx::prelude::*;

struct Loaded {
    plan: std::sync::Arc<TypedSimplePlan>,
    input: Vec<f32>,
    logits: Vec<f32>,
    shape: [usize; 4],
}

thread_local!(static STATE: RefCell<Option<Loaded>> = const { RefCell::new(None) });

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut bytes = Vec::<u8>::with_capacity(len);
    let at = bytes.as_mut_ptr();
    std::mem::forget(bytes);
    at
}

fn load_model(bytes: &[u8], height: usize, width: usize) -> TractResult<Loaded> {
    let shape = [1, 3, height, width];
    let plan = tract_onnx::onnx()
        .model_for_read(&mut std::io::Cursor::new(bytes))?
        .with_input_fact(0, f32::fact(shape).into())?
        .into_optimized()?
        .into_runnable()?;
    Ok(Loaded { plan, input: vec![0.0; 3 * height * width], logits: Vec::new(), shape })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn load(at: *const u8, len: usize, height: usize, width: usize) -> *mut f32 {
    let bytes = unsafe { std::slice::from_raw_parts(at, len) };
    match load_model(bytes, height, width) {
        Ok(mut loaded) => {
            let input = loaded.input.as_mut_ptr();
            STATE.with(|s| *s.borrow_mut() = Some(loaded));
            input
        }
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn run() -> *const f32 {
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let Some(loaded) = state.as_mut() else { return std::ptr::null() };
        let Ok(tensor) = Tensor::from_shape(&loaded.shape, &loaded.input) else {
            return std::ptr::null();
        };
        let Ok(out) = loaded.plan.run(tvec!(tensor.into())) else { return std::ptr::null() };
        let Ok(view) = out[0].to_plain_array_view::<f32>() else { return std::ptr::null() };
        loaded.logits.clear();
        loaded.logits.extend(view.iter().copied());
        loaded.logits.as_ptr()
    })
}

#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    for i in 0..len {
        unsafe { dest.add(i).write((i as u8).wrapping_mul(151).wrapping_add(17)) }
    }
    Ok(())
}

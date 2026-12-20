# Magnitude and HAL STREAM

Reference: https://github.com/magnitudedev/magnitude (README reviewed). Magnitude describes native GPU/RAM/SSD expert tiering, predictive prefetch, hardware-specific kernels and shared prefix caches for supported models. Its sparse MoE approach is not equivalent to streaming a dense ONNX graph. Desktop support does not establish iOS browser compatibility.

HAL experiment: first partition a small dense model into executable stages, store chunks in browser storage, schedule bounded transfers using Rust/WASM, and compare output parity, peak memory and latency against unpartitioned inference. Then investigate sparse expert routing and predictive prefetch. No native engine integration or weight changes claimed.

Context G01 is a seed curriculum, not a trained checkpoint. Separate held-out paraphrases and multi-turn tests from training; evaluate winner versus host, latest completed edition, correction handling, instruction leakage and unrelated memory. Do not promote weights until measured improvement and mobile compatibility are established.

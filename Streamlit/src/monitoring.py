import time

def log_inference_time(fn):
    start = time.time()
    fn()
    print("Inference Time:", time.time() - start)

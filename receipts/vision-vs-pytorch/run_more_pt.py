import json, os, sys, time
import numpy as np
import torch
from transformers import SamModel, YolosForObjectDetection

def bench_fn(fn, warm=10, runs=50):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts)//2]

target = sys.argv[1]
out_json = "/var/tmp/vision-bench-vs-pytorch/pytorch_more_baselines.json"
res = json.load(open(out_json)) if os.path.exists(out_json) else {}

img1024 = np.fromfile("/var/tmp/vision-bench-vs-pytorch/img_1024.f32", dtype=np.float32).reshape(1, 3, 1024, 1024)
pt_c = torch.tensor([[[[288.0, 469.3]]]], dtype=torch.float32, device="cuda")
pt_l = torch.tensor([[[1]]], dtype=torch.int64, device="cuda")

sam_cfgs = {
    "sam-vit-large": ("/mnt/storage/models/vision/sam-vit-large", 25),
    "slimsam-50":    ("/mnt/storage/models/vision/slimsam-50", 40),
    "slimsam-77":    ("/mnt/storage/models/vision/slimsam/uniform-77", 40),
}
yolos_cfgs = {
    "yolos-small": ("/mnt/storage/models/vision/yolos-small", "/var/tmp/vision-bench-vs-pytorch/img_yolos_small_512x864.f32", (512, 864)),
    "yolos-tiny":  ("/mnt/storage/models/vision/yolos-tiny",  "/var/tmp/vision-bench-vs-pytorch/img_yolos_tiny_800x1328.f32", (800, 1328)),
}

if target in sam_cfgs:
    mdir, runs = sam_cfgs[target]
    print(f"=== PyTorch {target} ===", flush=True)
    x32 = torch.from_numpy(img1024).cuda()
    m32 = SamModel.from_pretrained(mdir, torch_dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        emb = m32.get_image_embeddings(x32)
        out = m32(image_embeddings=emb, input_points=pt_c, input_labels=pt_l, multimask_output=True)
    emb.cpu().numpy().astype(np.float32).tofile(f"/var/tmp/vision-bench-vs-pytorch/{target}_emb_fp32.f32")
    out.pred_masks.cpu().numpy().astype(np.float32).tofile(f"/var/tmp/vision-bench-vs-pytorch/{target}_masks_fp32.f32")
    out.iou_scores.cpu().numpy().astype(np.float32).tofile(f"/var/tmp/vision-bench-vs-pytorch/{target}_ious_fp32.f32")
    t_enc32  = bench_fn(lambda: m32.get_image_embeddings(x32), warm=3, runs=min(runs, 10))
    t_full32 = bench_fn(lambda: m32(pixel_values=x32, input_points=pt_c, input_labels=pt_l, multimask_output=True), warm=3, runs=min(runs, 10))
    del m32; torch.cuda.empty_cache()

    x16 = x32.half()
    m16 = SamModel.from_pretrained(mdir, torch_dtype=torch.float16).cuda().eval()
    t_enc16  = bench_fn(lambda: m16.get_image_embeddings(x16), warm=8, runs=runs)
    t_full16 = bench_fn(lambda: m16(pixel_values=x16, input_points=pt_c, input_labels=pt_l, multimask_output=True), warm=8, runs=runs)
    c_enc = torch.compile(m16.vision_encoder, mode="reduce-overhead")
    t_enc_c  = bench_fn(lambda: c_enc(x16), warm=8, runs=runs)
    res[target] = {
        "fp32_enc_ms": round(t_enc32, 3), "fp32_full_ms": round(t_full32, 3),
        "fp16_enc_ms": round(t_enc16, 3), "fp16_full_ms": round(t_full16, 3),
        "compile_fp16_enc_ms": round(t_enc_c, 3),
        "ious": out.iou_scores[0, 0].cpu().tolist(),
    }
    print(f"  {target}: FP32 enc={t_enc32:.3f} full={t_full32:.3f} | FP16 enc={t_enc16:.3f} full={t_full16:.3f} | compile_fp16 enc={t_enc_c:.3f}", flush=True)
elif target in yolos_cfgs:
    mdir, imgp, (H, W) = yolos_cfgs[target]
    print(f"=== PyTorch {target} ({H}x{W}) ===", flush=True)
    arr = np.fromfile(imgp, dtype=np.float32).reshape(1, 3, H, W)
    x32 = torch.from_numpy(arr).cuda()
    m32 = YolosForObjectDetection.from_pretrained(mdir, torch_dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        o32 = m32(pixel_values=x32)
    o32.logits.cpu().numpy().astype(np.float32).tofile(f"/var/tmp/vision-bench-vs-pytorch/{target}_logits_fp32.f32")
    o32.pred_boxes.cpu().numpy().astype(np.float32).tofile(f"/var/tmp/vision-bench-vs-pytorch/{target}_boxes_fp32.f32")
    probs = o32.logits[0].softmax(-1)[:, :-1]
    scores, labels = probs.max(-1)
    dets = [(m32.config.id2label[int(l)], round(float(s), 3)) for s, l in zip(scores, labels) if s > 0.85]
    t32 = bench_fn(lambda: m32(pixel_values=x32), warm=5, runs=20)
    del m32; torch.cuda.empty_cache()

    x16 = x32.half()
    m16 = YolosForObjectDetection.from_pretrained(mdir, torch_dtype=torch.float16).cuda().eval()
    t16 = bench_fn(lambda: m16(pixel_values=x16), warm=10, runs=50)
    cm16 = torch.compile(m16, mode="reduce-overhead")
    tc16 = bench_fn(lambda: cm16(pixel_values=x16), warm=10, runs=50)
    res[target] = {
        "shape": [H, W], "fp32_ms": round(t32, 3), "fp16_ms": round(t16, 3), "compile_fp16_ms": round(tc16, 3),
        "dets_gt85": dets,
    }
    print(f"  {target}: FP32={t32:.3f} | FP16={t16:.3f} | compile_fp16={tc16:.3f} | dets={dets}", flush=True)

with open(out_json, "w") as f:
    json.dump(res, f, indent=2)

"""Compile euphon-vad-r ONNX -> AX650 AXMODEL with Pulsar2 8.0.

Config: AX650 / NPU1, activation U16, weight S8, output U16, MinMax,
SmoothQuant enabled, highest_mix_precision=false, compiler.check=0
(no simulation; accuracy is verified on board with axengine).

Usage: python3 compile.py [--npu NPU1] [--method MinMax]
Outputs: build/compile/{euphon-vad-r.axmodel, pulsar2_config.json, compile.log}
"""
import argparse
import json
import os
import subprocess
import sys

from common import BUILD, EXPORT, HERE

PULSAR2_HOME = os.environ.get("PULSAR2_HOME", os.path.expanduser("~/.cache/magnetar/pulsar2/8.0"))
PULSAR2 = os.path.join(PULSAR2_HOME, "bin", "pulsar2")


def write_config(meta, comp_dir, npu="NPU1", method="MinMax",
                 out_dtype="U16", act_dtype="U16", weight_dtype="S8",
                 target_hw="AX650", enable_onnxsim=False,
                 enable_smooth=True, smooth_alpha=None,
                 extra_layer_configs=None, precision_analysis=True):
    cal_dir = os.path.join(EXPORT, "calib_data")
    input_configs, input_processors = [], []
    for info in meta["inputs"]:
        name = info["name"]
        input_configs.append({
            "tensor_name": name,
            "calibration_dataset": os.path.join(cal_dir, name + ".tar.gz"),
            "calibration_format": "Numpy",
            "calibration_size": meta["num_calib_samples"],
            "calibration_mean": [],
            "calibration_std": [],
        })
        input_processors.append({
            "tensor_name": name, "tensor_layout": "NCHW",
            "src_dtype": "FP32", "src_layout": "NCHW",
        })
    shapes = ";".join(
        f"{i['name']}:{'x'.join(str(d) for d in i['shape'])}" for i in meta["inputs"])
    cfg = {
        "input": os.path.join(EXPORT, "model.onnx"),
        "output_dir": comp_dir,
        "output_name": "euphon-vad-r.axmodel",
        "work_dir": os.path.join(comp_dir, "work"),
        "model_type": "ONNX",
        "target_hardware": target_hw,
        "npu_mode": npu,
        "input_shapes": shapes,
        "onnx_opt": {
            "disable_onnx_optimization": False,
            "enable_onnxsim": enable_onnxsim,
            "model_check": True,
        },
        "quant": {
            "input_configs": input_configs,
            "calibration_method": method,
            "precision_analysis": precision_analysis,
            "precision_analysis_method": "EndToEnd",
            "highest_mix_precision": False,
            "enable_smooth_quant": enable_smooth,
            "layer_configs": [{
                "start_tensor_names": ["DEFAULT"],
                "end_tensor_names": ["DEFAULT"],
                "data_type": act_dtype,
                "weight_data_type": weight_dtype,
                "output_data_type": out_dtype,
            }] + (extra_layer_configs or []),
        },
        "input_processors": input_processors,
        "compiler": {"check": 0},
    }
    if smooth_alpha is not None:
        cfg["quant"]["smooth_quant_alpha"] = float(smooth_alpha)
    path = os.path.join(comp_dir, "pulsar2_config.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", default="NPU1")
    ap.add_argument("--method", default="MinMax")
    ap.add_argument("--out-dtype", default="U16")
    ap.add_argument("--act-dtype", default="U16")
    ap.add_argument("--weight-dtype", default="S8")
    ap.add_argument("--target-hw", default="AX650")
    ap.add_argument("--onnxsim", action="store_true")
    ap.add_argument("--no-smooth", action="store_true", help="disable SmoothQuant")
    ap.add_argument("--frontend-fp32", action="store_true",
                    help="keep /logmel* and /pitch* front-end nodes FP32")
    ap.add_argument("--opt-graph", default=None,
                    help="Pulsar2 optimized.onnx used to resolve frontend node names")
    ap.add_argument("--out-name", default="compile", help="build subdir name under build/")
    ap.add_argument("--config", action="store_true", help="only write config, do not compile")
    args = ap.parse_args()
    if not os.path.exists(PULSAR2):
        print(f"pulsar2 not found at {PULSAR2}; set PULSAR2_HOME", file=sys.stderr)
        sys.exit(1)
    meta = json.load(open(os.path.join(EXPORT, "model_meta.json")))
    comp_dir = os.path.join(BUILD, args.out_name)
    os.makedirs(comp_dir, exist_ok=True)
    extra = None
    if args.frontend_fp32:
        import onnx
        # Pulsar2 optimizes the graph before applying layer_configs; prefer the
        # checked-in optimized node-name list, then a given optimized graph.
        layers_json = os.path.join(HERE, "frontend_fp32_layers.json")
        opt = args.opt_graph or os.path.join(BUILD, "compile_base_squash", "work",
                                             "frontend", "optimized.onnx")
        if os.path.exists(layers_json):
            fe = json.load(open(layers_json))
            src = layers_json
        else:
            src = opt if os.path.exists(opt) else os.path.join(EXPORT, "model.onnx")
            m = onnx.load(src, load_external_data=False)
            fe = [n.name for n in m.graph.node
                  if n.name.startswith(("/logmel", "/pitch"))
                  and n.op_type not in ("Constant", "Log")]
        extra = [{
            "layer_names": fe,
            "data_type": "FP32",
            "weight_data_type": "FP32",
            "output_data_type": "FP32",
        }]
        print(f"frontend FP32 layers ({src}): {len(fe)}")
    cfg = write_config(meta, comp_dir, npu=args.npu, method=args.method,
                       out_dtype=args.out_dtype, act_dtype=args.act_dtype,
                       weight_dtype=args.weight_dtype, target_hw=args.target_hw,
                       enable_onnxsim=args.onnxsim, enable_smooth=not args.no_smooth,
                       extra_layer_configs=extra)
    print("config:", cfg)
    if args.config:
        return
    log_path = os.path.join(comp_dir, "compile.log")
    with open(log_path, "w") as lf:
        p = subprocess.run([PULSAR2, "build", "--config", cfg],
                           stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(f"compile failed rc={p.returncode}, tail of {log_path}:")
        with open(log_path, errors="ignore") as f:
            lines = f.readlines()
        print("".join(lines[-80:]))
        sys.exit(p.returncode)
    ax = os.path.join(comp_dir, "euphon-vad-r.axmodel")
    print("compiled:", ax, os.path.getsize(ax) if os.path.exists(ax) else "MISSING")


if __name__ == "__main__":
    main()

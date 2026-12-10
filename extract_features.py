

try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()
import json
import time
import pickle
import argparse
import platform
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

_IS_WINDOWS = platform.system() == 'Windows'




def load_conch_model(device: str = 'cuda', checkpoint: str = ''):

    try:
        from conch.open_clip_custom import create_model_from_pretrained

        # 确定 checkpoint_path：不能传 None，否则报 AttributeError
        if checkpoint and Path(checkpoint).exists():
            ckpt_arg = checkpoint
            print(f"  [CONCH] 使用本地权重: {checkpoint}")
        else:
            # 尝试常见的本地路径
            candidates = [
                './CONCH/checkpoints/pytorch_model.bin',
                './checkpoints/pytorch_model.bin',
                '../CONCH/checkpoints/pytorch_model.bin',
            ]
            ckpt_arg = None
            for c in candidates:
                if Path(c).exists():
                    ckpt_arg = c
                    print(f"  [CONCH] 找到本地权重: {c}")
                    break

            if ckpt_arg is None:
                # 没有本地权重，用 hf_hub
                ckpt_arg = "hf_hub:MahmoodLab/conch"
                print(f"  [CONCH] 使用 HuggingFace Hub")

        model, preprocess = create_model_from_pretrained(
            'conch_ViT-B-16', ckpt_arg)
        model = model.visual
        print(f"  [CONCH] ✓ 加载成功，输出维度 512")

    except Exception as e:
        print(f"  [CONCH] 加载失败: {e}")
        print(f"  [CONCH] 回退到 timm ViT-B/16（特征维度仍为 768，与 CONCH 的 512 不同）")
        import timm
        from torchvision import transforms
        model = timm.create_model('vit_base_patch16_224', pretrained=True,
                                  num_classes=0)
        preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])
        print("  [警告] 正在使用 timm 备用模型，维度为 768 而非 512，"
              "后续步骤需确认维度一致")

    model = model.to(device).eval()
    return model, preprocess




def discover_wsi_image_dirs(data_csv: str, patch_root: str = '') -> list:
    import pandas as pd
    df = pd.read_csv(data_csv)

    if 'wsi_name' not in df.columns:
        raise ValueError("CSV 必须包含 'wsi_name' 列")

    has_patch_dir = 'patch_dir' in df.columns
    has_coord_file = 'coord_file' in df.columns

    results = []
    not_found = []

    print(f"  扫描 {len(df)} 个 WSI 的 patch 目录...", flush=True)
    for _, row in tqdm(df.iterrows(), total=len(df),
                       desc='  路径发现', unit='wsi', mininterval=0.5):
        wsi_name = str(row['wsi_name'])

        image_dir    = None
        index_json   = None

        # ── 策略1：用 patch_dir 列 ──────────────────────────────
        if has_patch_dir and pd.notna(row.get('patch_dir', None)):
            p = Path(str(row['patch_dir']))
            if p.is_dir():
                # 判断是否直接就是 images 目录
                sample_imgs = list(p.glob('*.png'))[:1] + list(p.glob('*.jpg'))[:1]
                if sample_imgs:
                    image_dir = p
                # 或者是 WSI 根目录，images 在子目录里
                elif (p / 'images').is_dir():
                    image_dir = p / 'images'

        # ── 策略2：用 coord_file 列反推 WSI 目录 ─────────────────
        if image_dir is None and has_coord_file and pd.notna(row.get('coord_file', None)):
            cf   = Path(str(row['coord_file']))
            wsi_root = cf.parent          # coord_file 的父目录就是 WSI 根目录
            if (wsi_root / 'images').is_dir():
                image_dir = wsi_root / 'images'
            if cf.exists():
                index_json = cf

        # ── 策略3：patch_root / wsi_name ─────────────────────────
        if image_dir is None and patch_root:
            wsi_root = Path(patch_root) / wsi_name
            if (wsi_root / 'images').is_dir():
                image_dir = wsi_root / 'images'
            elif wsi_root.is_dir():
                image_dir = wsi_root

        if image_dir is None:
            not_found.append(wsi_name)
            continue

        # 找 index.json（存 wsi_width/height）
        if index_json is None:
            wsi_root = image_dir.parent
            candidates = [
                wsi_root / f"{wsi_name}_index.json",
                wsi_root / "index.json",
            ]
            for c in candidates:
                if c.exists():
                    index_json = c
                    break

        results.append((wsi_name, image_dir, index_json))

    if not_found:
        print(f"  [警告] 找不到 patch 目录的 WSI: {len(not_found)} 个")
        if len(not_found) <= 5:
            for w in not_found:
                print(f"    - {w}")
        else:
            for w in not_found[:3]:
                print(f"    - {w}")
            print(f"    ... 共 {len(not_found)} 个")

    print(f"  成功找到 {len(results)} 个 WSI 的 patch 目录")
    return results


class _PatchDataset(Dataset):
    """多进程并行加载 patch 用的 Dataset。"""
    def __init__(self, img_files, preprocess):
        self.files      = img_files
        self.preprocess = preprocess

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _parse_coord(fname: str):
        stem = Path(fname).stem
        parts = stem.split('_')
        try:
            if len(parts) >= 2:
                return int(parts[0]), int(parts[1])
        except ValueError:
            pass
        return 0, 0

    def __getitem__(self, idx):
        p = self.files[idx]
        try:
            tensor = self.preprocess(Image.open(p).convert('RGB'))
            ok = True
        except Exception:
            # 坏图返回零张量,主进程会过滤
            tensor = torch.zeros(3, 224, 224)
            ok = False
        x, y = self._parse_coord(p.name)
        return tensor, x, y, ok


def extract_one_wsi(
    wsi_name:    str,
    image_dir:   Path,
    index_json:  Path | None,
    model:       torch.nn.Module,
    preprocess,
    device:      str,
    batch_size:  int,
    num_workers: int = 4,
    show_inner_bar: bool = True,
) -> dict | None:

    t0 = time.time()

    # ── 读取 WSI 尺寸 ───────────────────────────────────────────
    wsi_width  = 1
    wsi_height = 1
    n_original = 0
    if index_json and index_json.exists():
        try:
            with open(index_json, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            wsi_width  = int(meta.get('wsi_width',  meta.get('width',  1)))
            wsi_height = int(meta.get('wsi_height', meta.get('height', 1)))
            patches_meta = meta.get('patches', {})
            n_original   = len(patches_meta) if patches_meta else 0
        except Exception:
            pass

    # ── 收集图像文件 ────────────────────────────────────────────
    print(f"  [{wsi_name}] 扫描图像文件...", flush=True)
    t_scan = time.time()
    img_files = sorted(
        list(image_dir.glob('*.png')) +
        list(image_dir.glob('*.jpg')) +
        list(image_dir.glob('*.jpeg'))
    )
    if not img_files:
        print(f"  [跳过] {wsi_name}: {image_dir} 下无图像文件", flush=True)
        return None
    if n_original == 0:
        n_original = len(img_files)
    print(f"  [{wsi_name}] 共 {len(img_files)} 张 patch  "
          f"(扫描耗时 {time.time()-t_scan:.1f}s),开始提取...", flush=True)

    # ── DataLoader 多进程并行读图 ───────────────────────────────
    dataset = _PatchDataset(img_files, preprocess)
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device != 'cpu'),
    )
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = (len(img_files) > batch_size)
        loader_kwargs['prefetch_factor']    = 2
    loader = DataLoader(dataset, **loader_kwargs)

    all_features = []
    all_coords   = []
    n_bad        = 0

    use_amp = (device != 'cpu')
    inner_bar = tqdm(
        loader,
        total=len(loader),
        desc=f"  └ {wsi_name[:32]}",
        unit='batch',
        leave=False,
        mininterval=0.5,
        dynamic_ncols=True,
        disable=not show_inner_bar,
    )

    with torch.no_grad():
        for batch_imgs, batch_x, batch_y, batch_ok in inner_bar:
            batch_imgs = batch_imgs.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast('cuda'):
                    out = model(batch_imgs)
            else:
                out = model(batch_imgs)
            if isinstance(out, (tuple, list)):
                out = out[0]
            feats = F.normalize(out.float(), dim=-1).cpu().numpy()

            ok_mask = batch_ok.numpy().astype(bool)
            n_bad += int((~ok_mask).sum())
            if ok_mask.all():
                all_features.append(feats)
                xs, ys = batch_x.numpy(), batch_y.numpy()
            else:
                all_features.append(feats[ok_mask])
                xs = batch_x.numpy()[ok_mask]
                ys = batch_y.numpy()[ok_mask]
            for x, y in zip(xs, ys):
                all_coords.append([int(x), int(y)])

            inner_bar.set_postfix(done=len(all_coords), bad=n_bad, refresh=False)

    inner_bar.close()

    if not all_features:
        print(f"  [失败] {wsi_name}: 无有效特征", flush=True)
        return None

    features = np.concatenate(all_features, axis=0).astype(np.float32)
    coords   = np.array(all_coords, dtype=np.float32)
    n_kept   = len(features)

    elapsed = time.time() - t0
    rate    = n_kept / elapsed if elapsed > 0 else 0
    print(f"  [{wsi_name}] ✓ 完成 {n_kept}/{n_original} patch "
          f"(坏图 {n_bad}, 耗时 {elapsed:.1f}s, {rate:.0f} patch/s)", flush=True)

    return {
        'wsi_name':        wsi_name,
        'features':        features,
        'coords':          coords,
        'wsi_width':       wsi_width,
        'wsi_height':      wsi_height,
        'n_patches':       n_kept,
        'n_original':      n_original,
        'retention_rate':  float(n_kept / max(n_original, 1)),
        'feat_mean_norm':  float(np.linalg.norm(features.mean(axis=0))),
        'feat_mean_vec':   features.mean(axis=0).tolist(),
    }


# -----------------------------------------------------------------------
# 特征质量验证
# -----------------------------------------------------------------------

def validate_feature_quality(
    output_dir:          Path,
    retention_threshold: float = 0.3,
    shift_threshold:     float = 0.3,
) -> dict:
    pkl_files = sorted(output_dir.glob('*.pkl'))
    if not pkl_files:
        print(f"  [警告] {output_dir} 下无 pkl 文件，跳过质量验证")
        return {'error': '无特征文件'}

    retention_rates   = []
    low_retention_wsi = []
    mean_vecs         = []

    for p in tqdm(pkl_files, desc='  质量验证', leave=False):
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue

        rate = d.get('retention_rate', 1.0)
        retention_rates.append(rate)
        if rate < retention_threshold:
            low_retention_wsi.append({
                'wsi_name':       d.get('wsi_name', p.stem),
                'retention_rate': round(rate, 4),
                'n_kept':         d.get('n_patches', 0),
                'n_original':     d.get('n_original', 0),
            })

        mv = d.get('feat_mean_vec', None)
        if mv is not None:
            vec  = np.array(mv, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                mean_vecs.append(vec / norm)

    mean_ret     = float(np.mean(retention_rates)) if retention_rates else 1.0
    min_ret      = float(np.min(retention_rates))  if retention_rates else 1.0
    retention_ok = len(low_retention_wsi) / max(len(pkl_files), 1) < 0.1

    shift_std = 0.0
    shift_ok  = True
    if len(mean_vecs) >= 2:
        mat       = np.stack(mean_vecs)
        sim_mat   = mat @ mat.T
        n         = len(mean_vecs)
        upper_idx = np.triu_indices(n, k=1)
        cos_dists = 1.0 - sim_mat[upper_idx]
        shift_std = float(cos_dists.std())
        shift_ok  = shift_std < shift_threshold

    report = {
        'generated_at': datetime.now().isoformat(),
        'n_wsi':        len(pkl_files),
        'retention': {
            'mean':      round(mean_ret, 4),
            'min':       round(min_ret,  4),
            'low_count': len(low_retention_wsi),
            'low_wsi':   low_retention_wsi[:20],
            'threshold': retention_threshold,
            'pass':      retention_ok,
        },
        'distribution_shift': {
            'cos_dist_std': round(shift_std, 4),
            'threshold':    shift_threshold,
            'pass':         shift_ok,
            'warning':      '' if shift_ok else (
                f'跨WSI特征分布标准差={shift_std:.4f}超过阈值，可能存在批次效应'),
        },
        'overall_pass': retention_ok and shift_ok,
    }

    report_path = output_dir / 'feature_quality_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n  [Agent1 质量报告]")
    print(f"  WSI 总数: {len(pkl_files)}")
    print(f"  patch 保留率: 均值={mean_ret:.3f}  最低={min_ret:.3f}  "
          f"低保留={len(low_retention_wsi)}/{len(pkl_files)}  "
          f"{'✓' if retention_ok else '⚠'}")
    print(f"  特征分布偏移: std={shift_std:.4f}  "
          f"{'✓ 正常' if shift_ok else '⚠ 疑似批次效应'}")
    print(f"  整体: {'✅ 通过' if report['overall_pass'] else '⚠ 存在问题'}")
    print(f"  报告: {report_path}")
    return report


# -----------------------------------------------------------------------
# 主函数
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--data_csv',            default='',
                        help='all_data.csv，含 wsi_name 列；若有 patch_dir 列则优先用它找图像')
    parser.add_argument('--output_dir',          required=True,
                        help='特征输出目录（同时也是质量报告的输出目录）')
    parser.add_argument('--patch_root',          default='',
                        help='patch 根目录（备用，当 CSV 无 patch_dir 列时使用）')
    parser.add_argument('--checkpoint',          default='',
                        help='CONCH 本地权重路径，如 ./CONCH/checkpoints/pytorch_model.bin')
    parser.add_argument('--batch_size',          type=int,   default=256)
    parser.add_argument('--num_workers',         type=int,
                        default=0 if _IS_WINDOWS else 4,
                        help='DataLoader 并行进程数；Windows 建议 0，Linux 建议 4-8')
    parser.add_argument('--device',              default='cuda')
    parser.add_argument('--retention_threshold', type=float, default=0.3)
    parser.add_argument('--shift_threshold',     type=float, default=0.3)
    # 只做质量验证，不重新提取（你的场景）
    parser.add_argument('--validate_only',       action='store_true',
                        help='仅对已有特征做质量验证，不重新提取')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 仅质量验证模式 ────────────────────────────────────────────
    if args.validate_only:
        print(f"[仅质量验证模式] 目录: {output_dir}")
        validate_feature_quality(
            output_dir,
            retention_threshold=args.retention_threshold,
            shift_threshold=args.shift_threshold,
        )
        return

    # ── 完整提取模式 ──────────────────────────────────────────────
    assert args.data_csv, "--data_csv 在提取模式下是必须的"

    # Fix 2：从 CSV 的 patch_dir 列发现路径
    print(f"发现 WSI 路径...")
    wsi_list = discover_wsi_image_dirs(args.data_csv, args.patch_root)
    if not wsi_list:
        print("错误：没有找到任何 WSI，请检查 --data_csv 和 --patch_root 参数")
        return

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"\n加载 CONCH 模型（device={device}）...")
    model, preprocess = load_conch_model(device, args.checkpoint)

    success = skip = fail = 0
    total = len(wsi_list)
    t_overall = time.time()

    print(f"\n{'='*60}")
    print(f"开始提取 {total} 个 WSI")
    print(f"  batch_size  = {args.batch_size}")
    print(f"  num_workers = {args.num_workers}")
    print(f"  device      = {device}")
    print(f"{'='*60}\n")

    outer_bar = tqdm(wsi_list, desc='WSI 总进度', unit='wsi',
                     dynamic_ncols=True, mininterval=0.3)
    for i, (wsi_name, image_dir, index_json) in enumerate(outer_bar, 1):
        out_path = output_dir / f"{wsi_name}.pkl"
        if out_path.exists():
            skip += 1
            outer_bar.set_postfix(ok=success, skip=skip, fail=fail,
                                  cur='[skip] ' + wsi_name[:24], refresh=False)
            continue

        outer_bar.set_postfix(ok=success, skip=skip, fail=fail,
                              cur=wsi_name[:30], refresh=True)
        print(f"\n[{i}/{total}] 处理: {wsi_name}", flush=True)

        try:
            result = extract_one_wsi(
                wsi_name, image_dir, index_json,
                model, preprocess, device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                show_inner_bar=True,
            )
        except Exception as e:
            print(f"  [异常] {wsi_name}: {e}", flush=True)
            fail += 1
            continue

        if result is None:
            fail += 1
            continue

        tmp = out_path.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(result, f, protocol=4)
        tmp.rename(out_path)
        success += 1

        # 估算总剩余时间
        elapsed_all = time.time() - t_overall
        done_now    = success + fail
        if done_now > 0:
            eta = elapsed_all / done_now * (total - i)
            print(f"  累计: 完成={success} 跳过={skip} 失败={fail}  "
                  f"已用 {elapsed_all/60:.1f} min,预计剩余 {eta/60:.1f} min",
                  flush=True)

    outer_bar.close()
    print(f"\n{'='*60}")
    print(f"总耗时 {(time.time()-t_overall)/60:.1f} min")
    print(f"完成={success}  跳过(已存在)={skip}  失败={fail}")
    print(f"{'='*60}")

    print("\n执行特征质量验证...")
    validate_feature_quality(
        output_dir,
        retention_threshold=args.retention_threshold,
        shift_threshold=args.shift_threshold,
    )


if __name__ == '__main__':
    main()


# =======================================================================
# ★ BaseAgent 接入层（追加，不修改上方任何原有代码）
#   将原有的提取、验证函数包装进感知-决策-行动闭环
# =======================================================================

import sys as _sys_a1
_sys_a1.path.insert(0, str(Path(__file__).parent))
from agent_base import BaseAgent, FilePersistentBus
from agent_core import LLMReasoner, MSG_TYPE


class FeatureExtractionAgent(BaseAgent):
    """
    Agent 1 — 特征提取智能体（BaseAgent 版）

    perceive : 检查收件箱（Agent0 的 start_feature_extraction 指令）
               + 感知 data_csv 是否存在、output_dir 是否已有特征文件
    decide   : 用自己的 LLM 决定是全量提取还是仅质量验证
    act      : 直接调用原有函数（load_conch_model / extract_one_wsi /
               validate_feature_quality），不经任何 subprocess；
               完成后向 Agent2 发送 start_clustering 指令
    """

    AGENT_GOAL = '为所有WSI提取高质量CONCH特征，保留率>30%，无明显批次效应'
    AGENT_ROLE = '特征提取专家，使用CONCH编码器将病理patch转化为高维特征向量'

    IDLE         = 'idle'
    WAITING      = 'waiting_start'
    EXTRACTING   = 'extracting'
    VALIDATING   = 'validating'
    DONE         = 'done'

    def __init__(self, bus: FilePersistentBus, reasoner: LLMReasoner,
                 work_dir: Path, data_csv: str, output_dir: Path,
                 patch_root: str = '', checkpoint: str = '',
                 device: str = 'cuda', batch_size: int = 256,
                 num_workers: int = 0 if _IS_WINDOWS else 4,
                 retention_threshold: float = 0.3,
                 shift_threshold: float = 0.3):
        super().__init__('Agent1', bus, reasoner, work_dir)
        self.data_csv             = data_csv
        self.output_dir           = Path(output_dir)
        self.patch_root           = patch_root
        self.checkpoint           = checkpoint
        self.device               = device
        self.batch_size           = batch_size
        self.num_workers          = num_workers
        self.retention_threshold  = retention_threshold
        self.shift_threshold      = shift_threshold
        self.update_state(status=self.WAITING, quality_report=None)

    # ── 感知 ───────────────────────────────────────────────────────────
    def perceive(self) -> dict:
        msgs  = self.receive_messages()
        state = self.get_state()

        # 来自 Agent0 的启动指令
        start_cmd = next(
            (m for m in msgs
             if m['type'] == MSG_TYPE.EVENT
             and m['content'].get('cmd') == 'start_feature_extraction'),
            None)

        existing_features = list(self.output_dir.glob('*.pkl')) \
                            if self.output_dir.exists() else []
        quality_report_exists = (self.output_dir / 'feature_quality_report.json').exists()

        has_new = bool(start_cmd
                       or (state['status'] == self.WAITING and start_cmd))

        return {
            'messages':             msgs,
            'start_cmd':            start_cmd,
            'n_existing_features':  len(existing_features),
            'quality_report_exists':quality_report_exists,
            'current_status':       state['status'],
            'has_new':              has_new,
        }

    # ── 决策：用 LLM 判断是全量提取还是仅做质量验证 ───────────────────
    def decide(self, perception: dict) -> dict:
        if not perception['start_cmd']:
            return {'action': 'wait'}
        if perception['current_status'] in (self.EXTRACTING, self.VALIDATING):
            return {'action': 'wait'}

        cfg = perception['start_cmd']['content'].get('config', {})
        return self.llm_decide(
            context={
                'n_existing_features':  perception['n_existing_features'],
                'quality_report_exists':perception['quality_report_exists'],
                'data_csv':             self.data_csv,
                'output_dir':           str(self.output_dir),
                'hint': ('若特征文件已全部存在且质量报告显示通过，'
                         '直接做验证即可；否则需要重新提取'),
            },
            goal=self.AGENT_GOAL,
            options=['extract_and_validate', 'validate_only', 'wait'],
            schema={
                'action':        'extract_and_validate | validate_only | wait',
                'validate_only': '是否跳过提取只做验证（bool）',
                'reason':        '决策理由',
            },
            fallback_fn=lambda ctx: {
                'action': 'validate_only'
                          if ctx['n_existing_features'] > 0 and ctx['quality_report_exists']
                          else 'extract_and_validate',
                'validate_only': ctx['n_existing_features'] > 0 and ctx['quality_report_exists'],
                'reason': '规则降级：有特征且有报告则仅验证，否则全量提取',
            },
        )

    # ── 行动：直接调用原有函数，无 subprocess ─────────────────────────
    def act(self, decision: dict) -> None:
        action = decision.get('action', 'wait')
        if action == 'wait':
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        validate_only = decision.get('validate_only', False)

        # ── 全量提取 ─────────────────────────────────────────────────
        if not validate_only:
            self.update_state(status=self.EXTRACTING)
            print(f"  [Agent1] 开始特征提取: {self.data_csv}")

            try:
                # 直接调用原有函数（无 subprocess）
                wsi_list = discover_wsi_image_dirs(self.data_csv, self.patch_root)
                if not wsi_list:
                    self.alert({'trigger': 'extraction_failed',
                                'reason': '未找到任何WSI patch目录'}, priority=2)
                    return

                _dev = self.device if torch.cuda.is_available() else 'cpu'
                model, preprocess = load_conch_model(_dev, self.checkpoint)

                success = skip = fail = 0
                total = len(wsi_list)
                t_overall = time.time()

                print(f"  [Agent1] 开始提取 {total} 个 WSI  "
                      f"(batch_size={self.batch_size}, num_workers={self.num_workers})",
                      flush=True)

                outer_bar = tqdm(wsi_list, desc='  Agent1 提取', unit='wsi',
                                 dynamic_ncols=True, mininterval=0.3)
                for i, (wsi_name, image_dir, index_json) in enumerate(outer_bar, 1):
                    out_path = self.output_dir / f'{wsi_name}.pkl'
                    if out_path.exists():
                        skip += 1
                        outer_bar.set_postfix(ok=success, skip=skip, fail=fail,
                                              refresh=False)
                        continue

                    outer_bar.set_postfix(ok=success, skip=skip, fail=fail,
                                          cur=wsi_name[:24], refresh=True)
                    print(f"\n  [{i}/{total}] {wsi_name}", flush=True)

                    try:
                        result = extract_one_wsi(
                            wsi_name, image_dir, index_json,
                            model, preprocess, _dev,
                            batch_size=self.batch_size,
                            num_workers=self.num_workers,
                            show_inner_bar=True,
                        )
                    except Exception as ex:
                        print(f"    [异常] {ex}", flush=True)
                        fail += 1
                        continue

                    if result is None:
                        fail += 1
                        continue
                    tmp = out_path.with_suffix('.tmp')
                    with open(tmp, 'wb') as f:
                        pickle.dump(result, f, protocol=4)
                    tmp.rename(out_path)
                    success += 1

                outer_bar.close()
                print(f"  [Agent1] 提取完成: 成功={success} 跳过={skip} 失败={fail}  "
                      f"总耗时 {(time.time()-t_overall)/60:.1f} min")

            except Exception as e:
                self.update_state(status=self.IDLE)
                self.alert({'trigger': 'extraction_failed', 'reason': str(e)}, priority=2)
                print(f"  [Agent1] ❌ 提取异常: {e}")
                return

        # ── 质量验证（直接调用原有函数）─────────────────────────────
        self.update_state(status=self.VALIDATING)
        print(f"  [Agent1] 执行质量验证...")

        report = validate_feature_quality(
            self.output_dir,
            retention_threshold=self.retention_threshold,
            shift_threshold=self.shift_threshold,
        )
        self.update_state(status=self.DONE, quality_report=report)

        quality_ok = report.get('overall_pass', False)
        print(f"  [Agent1] ✓ 质量验证完成: {'通过' if quality_ok else '存在问题'}")

        # ── 质量差时告警 Agent0 ──────────────────────────────────────
        if not quality_ok:
            issues = []
            if not report.get('retention', {}).get('pass', True):
                issues.append(f"低保留率WSI: {report['retention']['low_count']}个")
            if not report.get('distribution_shift', {}).get('pass', True):
                issues.append(f"批次效应偏移std={report['distribution_shift']['cos_dist_std']:.4f}")
            self.alert({
                'trigger': 'feature_quality_warn',
                'issues':  issues,
                'report':  report,
            }, priority=1)

        # ── 通知 Agent2 开始聚类（消息驱动，不等待）────────────────
        self.send_to('Agent2', {
            'cmd':         'start_clustering',
            'feature_dir': str(self.output_dir),
            'quality_ok':  quality_ok,
            'n_wsi':       report.get('n_wsi', 0),
        }, msg_type=MSG_TYPE.EVENT)

        # 通知 Agent0 阶段完成
        self.send_to('Agent0', {
            'stage_complete': 'features',
            'quality_ok':     quality_ok,
        }, msg_type=MSG_TYPE.EVENT)

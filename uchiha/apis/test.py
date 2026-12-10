import time

import numpy as np
import torch
from tqdm import tqdm

from uchiha.utils import get_root_logger
from uchiha.utils.metrics import (
    calculate_ag,
    calculate_brisque,
    calculate_il_niqe,
    calculate_niqe,
    calculate_piqe,
    calculate_psnr_ssim,
    calculate_sam,
    calculate_uqi,
)
from .reference_aggregation import aggregate_reference_scores


def simple_test(dataloader, model, metric):
    """ simple test

    Args:
        dataloader (torch.utils.data.Dataloader): validation set's dataloader
        model (torch.nn.Module): model built from configuration file
        metric (str): model's performance metrics for specific tasks

    """
    dataset = dataloader.dataset
    targets = []
    preds = []
    indexes = []
    model.eval()

    pbar = tqdm(dataloader, desc="testing", total=len(dataloader))

    with torch.no_grad():
        for idx, data in enumerate(pbar):
            # data
            sample = data['sample'].cuda()
            # forward
            pred = model(sample)

            targets.append(data['target'].numpy())
            indexes.append(data['index'].numpy())
            preds.append(pred.cpu().numpy())

            pbar.set_postfix(iter=f"{idx + 1}/{len(dataloader)}")

    # evaluate
    results = dataset.evaluate(preds, targets, metric, indexes)

    pbar.close()

    return results


def complex_test(dataloader, model, device, no_reference=False, include_no_reference=False,
                 reference_strategy='reference_average'):
    """ test: metric speed

    Args:
        dataloader (torch.utils.data.Dataloader): validation set's dataloader
        model (torch.nn.Module): model built from configuration file
        device (torch.device): device to run the model
        no_reference(bool): only no-reference metrics: NIQE AG BRISQUE PIQE IL-NIQE
        include_no_reference(bool): also report no-reference metrics when full-reference metrics are enabled
        reference_strategy(str): real HyperHazeOff multi-reference protocol

    """
    logger = get_root_logger()
    logger.info('start testing...')

    psnrs, ssims, uqis, sams = [], [], [], []
    niqes, ags, brisques, piqes, il_niqes = [], [], [], [], []
    dataset = dataloader.dataset
    real_pairs = getattr(dataset, 'real_pairs', None)
    scene_scores = {} if real_pairs is not None and not no_reference else None
    evaluated_pair_indices = set()
    model.eval()

    # 时间统计容器
    total_inference_time = 0.0
    total_samples = 0

    pbar = tqdm(dataloader, desc="testing", total=len(dataloader))

    model.eval()
    with torch.no_grad():
        for idx, data in enumerate(pbar):
            # data
            sample = data['sample'].to(device, non_blocking=True)
            target = data['target'].numpy()
            # forward
            batch_size = sample.shape[0]

            # 推理与精确计时
            if 'cuda' in str(device):
                torch.cuda.synchronize()  # 等待数据加载完成

            start_time = time.perf_counter()

            # --- 推理开始 ---
            pred = model(sample)
            # --- 推理结束 ---

            if 'cuda' in str(device):
                torch.cuda.synchronize()  # 等待模型计算完成

            end_time = time.perf_counter()

            # 累加时间与样本数
            total_inference_time += (end_time - start_time)
            total_samples += batch_size

            pred = pred.cpu().numpy()

            # test
            for i in range(batch_size):
                # 提取单张图像 (C, H, W) -> 转置为 (H, W, C)
                pred_img = pred[i].transpose(1, 2, 0)
                target_img = target[i].transpose(1, 2, 0)

                if no_reference or include_no_reference:
                    niqes.append(calculate_niqe(pred_img))
                    ags.append(calculate_ag(pred_img))
                    brisques.append(calculate_brisque(pred_img))
                    piqes.append(calculate_piqe(pred_img))
                    il_niqes.append(calculate_il_niqe(pred_img))

                if not no_reference:
                    p, s = calculate_psnr_ssim(target_img, pred_img)
                    scores = {
                        'psnr': p,
                        'ssim': s,
                        'uqi': calculate_uqi(target_img, pred_img),
                        'sam': calculate_sam(target_img, pred_img),
                    }
                    if scene_scores is not None:
                        pair_index = int(data['index'][i])
                        if pair_index in evaluated_pair_indices:
                            raise ValueError(f'Real reference pair {pair_index} was evaluated more than once.')
                        evaluated_pair_indices.add(pair_index)
                        hazy_path = real_pairs[pair_index][0]
                        scene_scores.setdefault(hazy_path, []).append(scores)
                    else:
                        psnrs.append(scores['psnr'])
                        ssims.append(scores['ssim'])
                        uqis.append(scores['uqi'])
                        sams.append(scores['sam'])

            pbar.set_postfix(iter=f"{idx + 1}/{len(dataloader)}")

    pbar.close()

    # 计算平均推理时间 (秒/张)
    if total_samples == 0:
        raise ValueError('Test dataset is empty; no samples were evaluated.')
    avg_inference_time = total_inference_time / total_samples
    logger.info('--- Evaluation Results ---')
    logger.info(f'Total Samples: {total_samples}')
    logger.info(f'Inference Speed: {avg_inference_time * 1000:.2f} ms/sample')  # 转换为毫秒更直观
    logger.info(f'FPS: {1.0 / avg_inference_time:.2f}')

    if scene_scores is not None:
        if (evaluated_pair_indices != set(range(len(real_pairs)))
                or len(scene_scores) != len(dataset.lq_path)):
            raise ValueError(
                'Incomplete HyperHazeOffReal evaluation: expected '
                f'{len(dataset.lq_path)} hazy scenes and {len(real_pairs)} reference pairs, '
                f'got {len(scene_scores)} scenes and {total_samples} pairs.'
            )
        full_reference = aggregate_reference_scores(scene_scores, reference_strategy)
        logger.info(f'Total Hazy Scenes: {len(scene_scores)}')
        logger.info(f'Reference Aggregation: {reference_strategy}')
        if reference_strategy == 'fixed_reference':
            logger.info('Fixed Reference Rule: first clean path in sorted order per hazy scene')
    elif psnrs:
        full_reference = {
            'psnr': float(np.mean(psnrs)),
            'ssim': float(np.mean(ssims)),
            'uqi': float(np.mean(uqis)),
            'sam': float(np.mean(sams)),
        }
    else:
        full_reference = None

    if full_reference is not None:
        logger.info(f"Mean PSNR: {full_reference['psnr']:.4f} dB")
        logger.info(f"Mean SSIM: {full_reference['ssim']:.4f}")
        logger.info(f"Mean UQI: {full_reference['uqi']:.4f}")
        logger.info(f"Mean SAM (°): {full_reference['sam']:.4f}")
    if niqes:
        logger.info(f'Mean NIQE: {np.mean(niqes):.4f}')
        logger.info(f'Mean AG: {np.mean(ags):.4f}')
        logger.info(f'Mean BRISQUE: {np.mean(brisques):.4f}')
        logger.info(f'Mean PIQE: {np.mean(piqes):.4f}')
        logger.info(f'Mean IL-NIQE: {np.mean(il_niqes):.4f}')

    return full_reference

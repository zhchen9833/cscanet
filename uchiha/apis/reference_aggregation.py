from statistics import fmean


REFERENCE_STRATEGIES = ('best_value', 'fixed_reference', 'reference_average')
HIGHER_IS_BETTER = frozenset(('psnr', 'ssim', 'uqi'))
LOWER_IS_BETTER = frozenset(('sam',))


def select_fixed_reference_pairs(real_pairs):
    """Choose the same lexicographically first clean reference for every method."""
    selected = {}
    for hazy_path, clean_path in sorted(real_pairs):
        selected.setdefault(hazy_path, (hazy_path, clean_path))
    if not selected:
        raise ValueError('No real hazy/clean pairs were found.')
    return list(selected.values())


def aggregate_reference_scores(scores_by_scene, strategy):
    """Reduce references within each scene before averaging over hazy scenes."""
    if strategy not in REFERENCE_STRATEGIES:
        raise ValueError(f'Unknown real-reference strategy: {strategy}')
    if not scores_by_scene:
        raise ValueError('No hazy scenes were evaluated.')

    metric_names = None
    scene_means = []
    for scene, reference_scores in scores_by_scene.items():
        if not reference_scores:
            raise ValueError(f'No reference scores were recorded for {scene}.')

        if metric_names is None:
            metric_names = tuple(reference_scores[0])
        for scores in reference_scores:
            if set(scores) != set(metric_names):
                raise ValueError(f'Inconsistent metric names for {scene}.')

        if strategy == 'fixed_reference' and len(reference_scores) != 1:
            raise ValueError(f'Fixed-reference evaluation requires one clean reference for {scene}.')

        scene_result = {}
        for name in metric_names:
            values = [scores[name] for scores in reference_scores]
            if strategy == 'best_value':
                if name in HIGHER_IS_BETTER:
                    scene_result[name] = max(values)
                elif name in LOWER_IS_BETTER:
                    scene_result[name] = min(values)
                else:
                    raise ValueError(f'No quality direction is defined for {name}.')
            elif strategy == 'fixed_reference':
                scene_result[name] = values[0]
            else:
                scene_result[name] = fmean(values)
        scene_means.append(scene_result)

    return {
        name: fmean(scene_scores[name] for scene_scores in scene_means)
        for name in metric_names
    }


def mean_over_references_and_scenes(scores_by_scene):
    """Preserve the existing reference-averaged evaluation entry point."""
    return aggregate_reference_scores(scores_by_scene, 'reference_average')

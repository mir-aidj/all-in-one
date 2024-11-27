import torch
from typing import List, Union
from tqdm import tqdm
from .get_stems import get_stems
from .spectrogram import extract_spectrograms
from .models import load_pretrained_model
from .helpers import run_inference, expand_paths, check_paths, save_results
from .utils import mkpath, load_result
from .typings import AnalysisResult, PathLike

def analyze(
    paths: Union[PathLike, List[PathLike]],  # Now expects directories containing stems
    out_dir: PathLike = None,
    model: str = 'harmonix-all',
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    include_activations: bool = False,
    include_embeddings: bool = False,
    spec_dir: PathLike = './spec',
    keep_byproducts: bool = False,
    overwrite: bool = False,
    multiprocess: bool = True,
) -> Union[AnalysisResult, List[AnalysisResult]]:
    return_list = True
    if not isinstance(paths, list):
        return_list = False
        paths = [paths]
    
    paths = [mkpath(p) for p in paths]
    paths = expand_paths(paths)
    stem_paths = [get_stems(path) for path in paths]
    spec_dir = mkpath(spec_dir)

    if out_dir is None or overwrite:
        todo_paths = paths
        exist_paths = []
    else:
        out_paths = [mkpath(out_dir) / path.with_suffix('.json').name for path in paths]
        todo_paths = [path for path, out_path in zip(paths, out_paths) if not out_path.exists()]
        exist_paths = [out_path for path, out_path in zip(paths, out_paths) if out_path.exists()]

    print(f'=> Found {len(exist_paths)} tracks already analyzed and {len(todo_paths)} to analyze.')

    results = []
    if exist_paths:
        results += [
            load_result(
                exist_path,
                load_activations=include_activations,
                load_embeddings=include_embeddings,
            )
            for exist_path in tqdm(exist_paths, desc='Loading existing results')
        ]

    if todo_paths:
        spec_paths = extract_spectrograms(stem_paths, spec_dir, multiprocess)
        
        model = load_pretrained_model(
            model_name=model,
            device=device,
        )

        with torch.no_grad():
            pbar = tqdm(zip(todo_paths, spec_paths), total=len(todo_paths))
            for path, spec_path in pbar:
                pbar.set_description(f'Analyzing {path.name}')

                result = run_inference(
                    path=path,
                    spec_path=spec_path,
                    model=model,
                    device=device,
                    include_activations=include_activations,
                    include_embeddings=include_embeddings,
                )

                if out_dir is not None:
                    save_results(result, out_dir)

                results.append(result)

    results = sorted(results, key=lambda result: paths.index(result.path))

    if not keep_byproducts:
        for path in spec_paths:
            path.unlink(missing_ok=True)
        spec_dir.rmdir()

    if not return_list:
        return results[0]
    return results

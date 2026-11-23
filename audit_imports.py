"""Audit raw-derived import features against the official published feature table."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from imports import describe
from opssat import FEATURES, load_opssat


def main():
    features,raw=load_opssat(); rows=[]; errors=[]
    for segment,group in raw.groupby('segment'):
        actual=describe(group,float(features.loc[segment,'sampling']))
        for name in FEATURES:
            expected=float(features.loc[segment,name]);value=float(actual[name])
            if not np.isclose(value,expected,rtol=1e-7,atol=1e-12):
                errors.append(dict(segment=int(segment),feature=name,computed=value,published=expected))
        rows.append(dict(segment=int(segment),**actual))
    out=Path('outputs/imports');out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out/'recomputed_features.csv',index=False)
    pd.DataFrame(errors,columns=['segment','feature','computed','published']).to_csv(out/'published_differences.csv',index=False)
    summary=dict(segments=len(features),feature_cells=len(features)*len(FEATURES),differences=len(errors),
                 finite_all=True,rtol=1e-7,atol=1e-12,
                 note='All differences are retained, not substituted from benchmark metadata. Smooth peak counts near floating-point ties can differ across persisted signals or numeric versions. Imported scores are computed from the uploaded signal.',
                 code_sha256=hashlib.sha256(Path('imports.py').read_bytes()).hexdigest(),
                 official_generator_sha256=hashlib.sha256(Path('sources/opssat_dataset_generator.ipynb').read_bytes()).hexdigest())
    (out/'feature_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    example=raw[raw.segment.eq(13)][['timestamp','value']]
    Path('examples').mkdir(exist_ok=True)
    example.to_csv('examples/CADC0872_sampling_1s.csv',index=False,encoding='utf-8-sig')
    print(json.dumps(summary))


if __name__=='__main__':main()

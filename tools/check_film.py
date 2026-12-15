"""Run both position-based models on the same reviewed examples used on screen."""
import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from forecast import inference

def main():
    read=lambda p:json.loads(p.read_text())
    folder=ROOT/'examples/film'
    descriptions=[(name+'.input.json',action) for name,action in (('ha-pass','pass'),('ha-shot','shot'),('second-pass','pass'),('second-shot','shot'))]
    descriptions += [(r['file'],r['trueAction']) for r in read(folder/'landscape.json')]
    forecasts={}
    for mode,key in [('old','cloud-weights'),('neuralPosition','v2-position'),('position','hybrid-position')]:
        w=read(ROOT/'reports'/(key+'.json'))
        for file,truth in descriptions:
            doc=read(folder/file)
            outcome=inference(doc,w)
            assert outcome==inference({**doc,'frames':doc['frames']+[{'t':10,'players':[]}]},w)
            forecasts.setdefault(file,{'observed':truth})[mode]=outcome
    print(json.dumps(forecasts,indent=2))
if __name__=='__main__':main()

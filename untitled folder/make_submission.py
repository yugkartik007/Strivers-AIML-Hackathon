import sys; sys.path.insert(0,'/home/claude/empty_room')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from features import *
tr_raw, te_raw = load_data("/mnt/user-data/uploads/train.csv","/mnt/user-data/uploads/test.csv")
Xtr, mtr = build_features(tr_raw); Xte, mte = build_features(te_raw)
assert list(Xtr.columns)==list(Xte.columns)
ytr = mtr[TARGET].values
probs=[]
for seed in range(3):   # small seed-average for stability
    m=HistGradientBoostingClassifier(max_iter=150,learning_rate=0.1,max_depth=6,min_samples_leaf=40,
        l2_regularization=1.0,class_weight="balanced",random_state=seed).fit(Xtr,ytr)
    probs.append(m.predict_proba(Xte)[:,1])
p=np.mean(probs,axis=0)
out=pd.DataFrame({"id":mte["id"].values,"occupant_presence":(p>=0.5).astype(int)})
# restore ORIGINAL test.csv order
orig=pd.read_csv("/mnt/user-data/uploads/test.csv",usecols=["id"])
sub=orig.merge(out,on="id",how="left")
sub.to_csv("/mnt/user-data/outputs/submission.csv",index=False)
pd.DataFrame({"id":mte["id"].values,"p_occupied":p}).to_csv("/home/claude/empty_room/test_probs.csv",index=False)

# ---------- automatic verification ----------
def verify(path="/mnt/user-data/outputs/submission.csv", test_path="/mnt/user-data/uploads/test.csv"):
    s=pd.read_csv(path); t=pd.read_csv(test_path,usecols=["id"])
    checks={
     "exactly 12,960 rows": len(s)==12960,
     "exactly 2 columns [id, occupant_presence]": list(s.columns)==["id","occupant_presence"],
     "no missing values": int(s.isna().sum().sum())==0,
     "only 0/1 values": set(s.occupant_presence.unique())<={0,1},
     "ids unique": s.id.is_unique,
     "ids identical to test.csv in same order": s.id.tolist()==t.id.tolist(),
     "no index column": "Unnamed: 0" not in s.columns,
    }
    for k,v in checks.items(): print(("PASS " if v else "FAIL ")+k)
    assert all(checks.values()),"INVALID SUBMISSION"
    print("\nprediction mix:",s.occupant_presence.value_counts().to_dict(), "| share occupied =",round(s.occupant_presence.mean(),3))
verify()
print(pd.read_csv("/mnt/user-data/outputs/submission.csv").head(3))

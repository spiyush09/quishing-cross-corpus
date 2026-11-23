import numpy as np, cv2, pandas as pd, sys
X=np.load("/tmp/trad_data/X.npy"); y=np.load("/tmp/trad_data/y.npy")
det=cv2.QRCodeDetector()
def dec(a):
    img=(a*255).astype(np.uint8)
    img=np.pad(img,4,constant_values=255)              # add quiet zone
    img=cv2.resize(img,None,fx=8,fy=8,interpolation=cv2.INTER_NEAREST)
    s,_,_=det.detectAndDecode(img)
    return s
lim=int(sys.argv[1]) if len(sys.argv)>1 else len(X)
out=[dec(X[i]) for i in range(lim)]
df=pd.DataFrame({"label":y[:lim].astype(int),"url":out})
df["ok"]=df.url.str.len()>0
print("decoded:",df.ok.mean(), "n",lim)
df.to_csv("/tmp/trad_data/decoded.csv",index=False)

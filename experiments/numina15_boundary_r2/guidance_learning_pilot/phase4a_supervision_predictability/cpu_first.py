from features import *
import associations,prediction
if __name__=='__main__':
    d,c=get_frame(False);dest=OUT/'cache/cpu_analysis';dest.mkdir(exist_ok=True)
    prediction.run(d,c,dest);associations.run(d,c,dest)

import associations, prediction,selective
from features import *
if __name__=='__main__':
    df,cols=get_frame(True);pred=prediction.run(df,cols,OUT);selective.run(df,pred,OUT);selective.increments(pred,OUT);associations.run(df,cols,OUT)

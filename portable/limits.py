"""Fail-closed limits in front of each real batch and before the only eval dispatch."""
from foundation import require

def budget(updates=2,batches=2,generations=257):
    for n in (updates,batches,generations):
        require(type(n) is int,'integer budget required')
    require(1<=updates<=2 and 1<=batches<=2 and 129<=generations<=257,'smoke limits: 1..2 updates, 1..2 batches, 129..257 samples including one eval')
    return dict(updates=updates,batches=batches,generations=generations)

def permit(lim,done,updates):
    budget(**lim)
    require(0<=updates<=done<=2,'invalid cursor')
    return done<lim['batches'] and updates<lim['updates'] and (done+1)*128+1<=lim['generations']

def timeline(lim,flags):
    # Test oracle. Real steps are committed exclusively by the production loop.
    done=updates=0
    for flag in flags:
        if not permit(lim,done,updates):break
        done+=1
        updates+=int(flag)
    return done,updates,128*done+1

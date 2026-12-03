"""Pure canonical ordering primitives shared by execution and public reconstruction."""
DELTAS=((-1,0),(1,0),(0,-1),(0,1),(0,0))

def advance_dynamic(occupancy,next_step,birth=None):
    result={p:expiry for p,expiry in occupancy.items() if expiry>=next_step}
    if birth:
        cell,lifetime=birth;result[cell]=max(result.get(cell,0),next_step+lifetime-1)
    return result

def mechanics(shape,robot,static,dynamic,action,status,pickup,dropoff,index,total,next_step,budget):
    dr,dc=DELTAS[int(action)];target=(robot[0]+dr,robot[1]+dc)
    collision=bool(not(0<=target[0]<shape[0] and 0<=target[1]<shape[1]) or target!=robot and (target in static or target in dynamic))
    position=robot if collision else target
    picked=bool(status=='pending' and position==pickup)
    delivered=bool(status=='picked' and position==dropoff)
    new_status='picked' if picked else 'completed' if delivered else status
    new_index=index+int(delivered);terminated=new_index==total;timeout=next_step>=budget and not terminated
    components={'time':-.1,'collision':-5. if collision else 0.,'pickup':1. if picked else 0.,'delivery':10. if delivered else 0.}
    return dict(position=position,status=new_status,index=new_index,collision=collision,pickup=picked,delivery=delivered,
        terminated=terminated,timeout=timeout,components=components,reward=float(sum(components.values())))

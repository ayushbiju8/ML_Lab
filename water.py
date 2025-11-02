from collections import deque
from math import gcd

def waterjug(m,n,d):
    if d>max(m,n) or d%gcd(m,n)!=0:
        print("Not possible")
        return 0
    
    q=deque([(0,0)])
    visited={(0,0)}
    parent={(0,0):None}

    while q:
        x,y=q.popleft()
        if x==d or y==d:
            path=[]
            cur=(x,y)
            while cur is not None:
                path.append(cur)
                cur=parent[cur]
            return path[::-1]
        
        states=[(x,0),(0,y),(m,y),(x,n),(x-min(x,n-y),y+min(x,n-y)),(x+min(y,m-x),y-min(y,m-x))]

        for mx,my in states:
            if (mx,my) not in visited:
                visited.add((mx,my))
                parent[(mx,my)]=(x,y)
                q.append((mx,my))

print("\n",waterjug(3,5,4))
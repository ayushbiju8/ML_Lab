from collections import deque

def waterjug(jug1,jug2,amount):
    if amount>jug1+jug2:
        print("Not Possible")
        return
    
    pq = deque([(0,0)])
    visited={(0,0)}
    parent={(0,0):None}
    while pq:
        waterin1,waterin2=pq.popleft()
        if waterin1 == amount or waterin2 == amount:
            path = []
            current = (waterin1,waterin2)
            while current is not None:
                path.append(current)
                current = parent[current]
            path.reverse()
            return path
    
        states = [(waterin1,0),(0,waterin2),(waterin1,jug2),(jug1,waterin2),(waterin1-min(waterin1,jug2-waterin2),waterin2+min(waterin1,jug2-waterin2)),(waterin1+min(waterin2,jug1-waterin1),waterin2-min(waterin2,jug1-waterin1))]

        for mx,my in states:
            if (mx,my) not in visited:
                visited.add((mx,my))
                parent[(mx,my)]=(waterin1,waterin2)
                pq.append((mx,my))

    print("Not Possible")
    return None
print(waterjug(3,5,4))
"""Original application primitives; tests run in the existing isolated Node container."""
def curriculum():
    rows = [
        ("Implement JS stepParticle(p,dt,g) returning a new particle with gravity applied to velocity and position using semi-implicit Euler.", "function stepParticle(p,dt,g){const vy=p.vy+g*dt;return {...p,vy,x:p.x+p.vx*dt,y:p.y+vy*dt}}", "(()=>{const p={x:0,y:0,vx:2,vy:0};const n=stepParticle(p,1,10);return n.x===2&&n.y===10&&n.vy===10&&p.y===0})()"),
        ("Implement JS overlaps(a,b) for axis-aligned rectangles with x,y,w,h; touching edges do not overlap.", "function overlaps(a,b){return a.x<b.x+b.w&&a.x+a.w>b.x&&a.y<b.y+b.h&&a.y+a.h>b.y}", "overlaps({x:0,y:0,w:2,h:2},{x:1,y:1,w:2,h:2})&&!overlaps({x:0,y:0,w:2,h:2},{x:2,y:0,w:2,h:2})"),
        ("Implement JS reducer(state,action) for a counter with increment, decrement and reset; preserve input.", "function reducer(s,a){return {...s,count:a.type==='increment'?s.count+1:a.type==='decrement'?s.count-1:a.type==='reset'?0:s.count}}", "(()=>{const s={count:3};return reducer(s,{type:'increment'}).count===4&&reducer(s,{type:'reset'}).count===0&&s.count===3})()"),
        ("Implement JS paginate(items,page,size) with zero-based page and positive size.", "function paginate(a,p,s){if(!Number.isInteger(p)||p<0||!Number.isInteger(s)||s<1)throw RangeError();return a.slice(p*s,(p+1)*s)}", "JSON.stringify(paginate([1,2,3,4,5],1,2))==='[3,4]'&&paginate([],0,2).length===0"),
        ("Repair JS frame timing: function advance(x,v,ms){return x+v*ms} where velocity is units per second.", "function advance(x,v,ms){return x+v*ms/1000}", "advance(0,10,500)===5&&advance(3,2,0)===3"),
        ("Implement JS parseNumber(s) returning null for blank or nonfinite input.", "function parseNumber(s){if(!s.trim())return null;const n=Number(s);return Number.isFinite(n)?n:null}", "parseNumber('  ')===null&&parseNumber('Infinity')===null&&parseNumber('0')===0"),
        ("Implement JS undo(history) returning a new history without its last entry, preserving at least one entry.", "function undo(h){return h.slice(0,Math.max(1,h.length-1))}", "JSON.stringify(undo([1,2,3]))==='[1,2]'&&undo([1]).length===1&&undo([]).length===0"),
        ("Implement JS resizePoint(p,oldW,oldH,newW,newH) scaling coordinates without mutation.", "function resizePoint(p,w,h,W,H){return {...p,x:p.x*W/w,y:p.y*H/h}}", "(()=>{const p={x:10,y:20};const n=resizePoint(p,100,100,200,50);return n.x===20&&n.y===10&&p.x===10})()"),
    ]
    for n in (3,5,8,12):
        rows.append((f"Implement JS function tick(p) moving a particle down {n} units and wrapping y at height 100; return new object.",f"function tick(p){{return {{...p,y:((p.y+{n})%100+100)%100}}}}",f"tick({{y:99}}).y==={n-1}&&tick({{y:0}}).y==={n}"))
    return rows

def application_audit():
    return [
        ("Implement JS function reflect(v,n) reflecting a 2D velocity vector v across a unit normal n, both objects with x,y.", "(()=>{const r=reflect({x:3,y:-4},{x:0,y:1});return r.x===3&&r.y===4})()"),
        ("Implement JS function cartTotal(items) summing price times quantity for each item, empty cart returns zero.", "cartTotal([{price:3,quantity:2},{price:5,quantity:3}])===21&&cartTotal([])===0"),
        ("Implement JS function hitCircle(p,c) checking whether point p lies inside or on circle c with x,y,r.", "hitCircle({x:3,y:4},{x:0,y:0,r:5})&&!hitCircle({x:6,y:0},{x:0,y:0,r:5})"),
        ("Implement JS function movingAverage(a,k) returning averages of complete sliding windows of positive size k.", "JSON.stringify(movingAverage([2,4,6,8],2))==='[3,5,7]'&&movingAverage([1],2).length===0"),
    ]

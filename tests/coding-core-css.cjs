/** Real layout checks for prevalidated, tightly bounded fixture styles only. */
'use strict';
const {readFileSync} = require('node:fs');
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const allowed = {
  'align-items': /^(center|start|end|stretch)$/,
  display: /^(grid|flex)$/,
  'flex-wrap': /^(wrap|nowrap)$/,
  'flex-direction': /^(row|column)$/,
  gap: /^[0-9]{1,2}px$/,
  'grid-template-columns': /^repeat\([2-4],\s*minmax\(0,\s*1fr\)\)$/,
};
const epsilon = 0.75;
function near(actual,expected,label) {
  assert.ok(Math.abs(actual-expected)<=epsilon, `${label}: ${actual} vs ${expected}`);
}

(async () => {
  const cases=JSON.parse(readFileSync(process.argv[2],'utf8'));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME || undefined,
    args:['--disable-background-networking']});
  let passed=0; const failed=[];
  try {
    const context=await browser.newContext();
    await context.route('**/*',route=>route.abort());
    const page=await context.newPage();
    for (const entry of cases) {
      try {
        for (const [key,value] of Object.entries(entry.css)) {
          assert.equal(typeof value,'string');
          assert.ok(allowed[key]?.test(value),'unsupported CSS property/value');
        }
        for (const viewport of [320,840]) {
          const w=viewport===320 ? 165 : 384;
          await page.setViewportSize({width:viewport,height:600});
          await page.setContent('<main style="margin:0;padding:0"><div id="sample"></div></main>');
          const {boxes,container} = await page.evaluate(({css,w}) => {
            const node=document.getElementById('sample');
            node.style.width=w+'px';
            for (const [key,value] of Object.entries(css)) node.style.setProperty(key,value);
            [36,18,24,24,36,18].map(h=>{
              const elem=document.createElement('div');
              elem.style.cssText=`min-width:0; flex:0 0 70px; height:${h}px;`;
              node.appendChild(elem);
            });
            const rect=n=>{const r=n.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height};};
            return {boxes:[...node.children].map(rect),container:rect(node)};
          },{css:entry.css,w});
          const {test,gap,columns}=entry.check;
          if(test==='grid') {
            const count=boxes.filter(b=>Math.abs(b.y-boxes[0].y)<epsilon).length;
            assert.equal(count,columns,'number of grid columns');
            near(boxes[1].x-boxes[0].x-boxes[0].w,gap,'grid gap');
            near(boxes[columns-1].x+boxes[columns-1].w,container.x+container.w,'equal columns fit');
          } else if (test==='stack') {
            near(boxes[1].x,boxes[0].x,'stack x');
            near(boxes[1].y-boxes[0].y-boxes[0].h,gap,'stack gap');
            assert.ok(boxes.at(-1).y>boxes[1].y,'items stacked in order');
          } else if(test==='row') {
            near(boxes[1].x-boxes[0].x-boxes[0].w,gap,'flex gap');
            near(boxes[1].y+boxes[1].h/2,boxes[0].y+boxes[0].h/2,'aligned row centers');
          } else {
            assert.equal(test,'wrap');
            near(boxes[1].x-boxes[0].x-boxes[0].w,gap,'wrapped row horizontal gap');
            assert.ok(boxes[0].y<boxes.at(-1).y,'last tile wraps');
            const n=boxes.filter(b=>Math.abs(b.y-boxes[0].y)<epsilon).length;
            assert.equal(n,Math.min(6,Math.floor((container.w+gap)/(70+gap))),'tiles fit each row');
            near(boxes[n].y-(boxes[0].y+36),gap,'wrapped visual row gap');
          }
        }
        passed++;
      } catch(e) {
        failed.push({id:entry.id,error:String(e)});
      }
    }
  } finally { await browser.close(); }
  console.log(JSON.stringify({passed,total:cases.length,viewports:[320,840],failed}));
  if(failed.length) process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1;});

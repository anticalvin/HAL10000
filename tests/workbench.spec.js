const {test,expect}=require('@playwright/test');
const path=require('path');
const root='http://127.0.0.1:8765';
test('source retrieval without neural setup',async({page})=>{
 await page.route('https://en.wikipedia.org/w/api.php?**',r=>r.fulfill({json:{query:{pages:{1:{title:'South Africa',extract:'South Africa has three capitals: Pretoria, Cape Town and Bloemfontein.',fullurl:'https://en.wikipedia.org/wiki/South_Africa',index:1}}}}}));
 await page.goto(root);await page.locator('#q').fill('South Africa capitals with citations');await page.locator('#send').click();
 await expect(page.locator('#chat a[href="https://en.wikipedia.org/wiki/South_Africa"]')).toBeVisible();
 await expect(page.locator('#chat')).toContainText('Pretoria');
});
test('artifact proposal accept undo and reload',async({page})=>{
 const openArtifact=async()=>{
  await page.locator('#menu').click();
  await page.locator('#drawerPrefs').click();
  await page.locator('#artifactStarter').click();
 };
 await page.goto(root);await openArtifact();
 const original=await page.locator('#sourcecode').inputValue();
 const candidate=original.replace('ORBITAL','REVISED');
 page.once('dialog',d=>d.accept(candidate));await page.locator('#proposeRevision').click();
 await expect(page.locator('#sourcecode')).toHaveValue(original);
 await page.locator('#previewRevision').click();await page.locator('#acceptRevision').click();
 await expect(page.locator('#sourcecode')).toHaveValue(candidate);
 await page.locator('#undoRevision').click();await expect(page.locator('#sourcecode')).toHaveValue(original);
 const download=page.waitForEvent('download');await page.locator('#savestudio').click();expect((await download).suggestedFilename()).toBe('hal-project.html');
 await page.reload();await openArtifact();await expect(page.locator('#sourcecode')).toHaveValue(original);
});
test('contradictory observations invalidate prediction',async({page})=>{
 await page.goto(root+'/laboratory.html');await page.locator('#cogform button').click();
 await expect(page.locator('#cogstats')).toContainText('complete',{timeout:30000});
 await page.locator('#predictCog button').click();await expect(page.locator('#cogprediction')).toContainText('36');
 await page.locator('#observations').fill('0:1 0:2');await expect(page.locator('#cogprediction')).toBeEmpty();
 await page.locator('#cogform button').click();await expect(page.locator('#cogresult')).toContainText('Conflicting observations');
});

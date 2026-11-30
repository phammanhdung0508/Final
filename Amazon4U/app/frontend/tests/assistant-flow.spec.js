import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
test.skip(!root, 'Start the store in local assistant mode and set FRETLINE_TEST_URL.');

test('local assistant cites evidence, opens and undoes Compare, and waits for cart confirmation', async ({ page }) => {
  const events = [];
  page.on('request', request => events.push({url:request.url(),method:request.method()}));
  await page.goto(`${root}/?view=shortlist&budget=25000`);
  await expect(page.getByRole('heading',{name:'12 setups fit $250.00'})).toBeVisible();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  const panel = page.getByRole('complementary',{name:'Shopping assistant'});
  const question = panel.getByLabel('Ask about these guitars');
  const send = async text => { await question.fill(text); await panel.getByRole('button',{name:'Send question'}).click(); };
  await send('What pickups does the first guitar have?');
  await expect(panel.getByRole('button',{name:/View listing details.*LyxPro/})).toBeVisible();
  await send('Compare the first two guitars');
  await expect(page.getByRole('heading',{name:'Compare guitars'})).toBeVisible();
  await panel.getByRole('button',{name:'Undo Compare'}).click();
  await expect(page.getByRole('heading',{name:'12 setups fit $250.00'})).toBeVisible();
  await send('Add the second guitar to my cart');
  await expect(panel.getByRole('button',{name:'Yes, add it'})).toBeVisible();
  await expect(page.getByRole('button',{name:'Cart (0)'})).toBeVisible();
  await panel.getByRole('button',{name:'Yes, add it'}).click();
  await expect(page.getByRole('dialog',{name:'Added to demo cart'})).toBeVisible();
  await page.getByRole('button',{name:'Keep shopping'}).click();
  await expect(page.getByRole('button',{name:'Cart (1)'})).toBeVisible();
  await send('Make my budget $230');
  await expect(panel.getByRole('button',{name:'Apply filter changes'})).toBeVisible();
  expect(new URL(page.url()).searchParams.get('budget')).toBe('25000');
  await panel.getByRole('button',{name:'Apply filter changes'}).click();
  expect(new URL(page.url()).searchParams.get('budget')).toBe('23000');
  const count = events.filter(event=>event.method==='POST' && event.url.endsWith('/api/chat')).length;
  expect(count).toBe(4);
  await page.reload();
  await expect(page.getByRole('button',{name:'Cart (1)'})).toBeVisible();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  await expect(panel.getByText('Make my budget $230',{exact:false})).toBeVisible();
  await expect(panel.getByRole('button',{name:'Yes, add it'})).toHaveCount(0);
  expect(events.filter(event=>event.method==='POST' && event.url.endsWith('/api/chat'))).toHaveLength(count);
  expect(events.filter(event=>new URL(event.url).origin!==new URL(root).origin)).toEqual([]);
});

test('a slow comparison reply does not navigate after the buyer leaves the shortlist', async ({ page }) => {
  await page.goto(`${root}/?view=shortlist&budget=25000`);
  await expect(page.getByRole('heading',{name:'12 setups fit $250.00'})).toBeVisible();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  const panel = page.getByRole('complementary',{name:'Shopping assistant'});
  let release;
  const blocked = new Promise(resolve=>{release=resolve});
  await page.route('**/api/chat', async route=>{ await blocked; await route.continue(); });
  try {
    const pending = page.waitForRequest(r=>r.method()==='POST' && r.url().endsWith('/api/chat'));
    await panel.getByLabel('Ask about these guitars').fill('Compare the first two guitars');
    await panel.getByRole('button',{name:'Send question'}).click();
    await pending;
    await page.getByRole('button',{name:'Browse',exact:true}).click();
    release();
    await expect(panel.getByText('I opened Compare with these 2 guitars.')).toBeVisible();
    await expect(page.getByRole('heading',{name:'Musical instruments',exact:true})).toBeVisible();
    await expect(panel.getByRole('button',{name:'Undo Compare'})).toHaveCount(0);
  } finally { release(); }
});

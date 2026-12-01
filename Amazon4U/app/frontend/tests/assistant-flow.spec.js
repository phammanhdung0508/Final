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
  const question = panel.getByLabel('Ask a shopping question');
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

test('docked chat leaves the store usable and keeps a draft during search', async ({ page }) => {
  await page.setViewportSize({width:1440,height:900});
  await page.goto(`${root}/?view=shortlist&budget=25000`);
  const launcher = page.getByRole('button',{name:'Ask the assistant'});
  await launcher.click();
  const panel = page.getByRole('complementary',{name:'Shopping assistant'});
  await expect(panel).toBeVisible();
  const main = await page.getByRole('main').boundingBox();
  const chat = await panel.boundingBox();
  expect(chat.x).toBeGreaterThanOrEqual(main.x + main.width - 1);
  await panel.getByLabel('Ask a shopping question').fill('Which pickups does it have?');
  await page.getByLabel('Search the catalog').fill('Shure SM7B');
  await page.getByRole('button',{name:'Search',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Search results for "Shure SM7B"'})).toBeVisible();
  await expect(panel.getByLabel('Ask a shopping question')).toHaveValue('Which pickups does it have?');
  await page.setViewportSize({width:390,height:844});
  const inline = await panel.boundingBox();
  const shop = await page.getByRole('main').boundingBox();
  expect(inline.y + inline.height).toBeLessThanOrEqual(shop.y + 1);
  await panel.getByRole('link',{name:'Continue shopping'}).click();
  await expect(page.getByRole('main')).toBeFocused();
  await panel.getByRole('button',{name:'Close assistant'}).click();
  await expect(panel).toHaveCount(0);
  await expect(launcher).toBeFocused();
});

test('chat links evidence to the open non-guitar listing', async ({ page }) => {
  await page.goto(`${root}/?view=listing&product=B0B89ZSYS7`);
  await expect(page.getByRole('heading',{name:/Shure SM7B/})).toBeVisible();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  const panel = page.getByRole('complementary',{name:'Shopping assistant'});
  await panel.getByLabel('Ask a shopping question').fill('How much is this?');
  await panel.getByRole('button',{name:'Send question'}).click();
  await expect(panel.getByText('Archived listing price: $399.00.')).toBeVisible();
  await panel.getByRole('button',{name:/View listing details.*Shure SM7B/}).click();
  expect(new URL(page.url()).searchParams.get('view')).toBe('listing');
  await expect(page.getByRole('heading',{name:/Shure SM7B/})).toBeVisible();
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
    await panel.getByLabel('Ask a shopping question').fill('Compare the first two guitars');
    await panel.getByRole('button',{name:'Send question'}).click();
    await pending;
    await page.getByRole('button',{name:'Browse',exact:true}).click();
    release();
    await expect(panel.getByText('I opened Compare with these 2 guitars.')).toBeVisible();
    await expect(page.getByRole('heading',{name:'Musical instruments',exact:true})).toBeVisible();
    await expect(panel.getByRole('button',{name:'Undo Compare'})).toHaveCount(0);
  } finally { release(); }
});

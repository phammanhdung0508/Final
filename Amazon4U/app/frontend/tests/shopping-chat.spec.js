import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
test.skip(!root, 'Start the scripted shopping preview first.');

test('new chat compares Browse results and remembers a product after Undo', async ({ page }) => {
  await page.goto(`${root}/?view=browse&q=Shure+SM7B`);
  const listings = page.locator('article[data-asin]');
  await expect(listings.nth(1)).toBeVisible();
  const firstTwo = await listings.evaluateAll(rows => rows.slice(0, 2).map(row => row.dataset.asin));
  const chat = page.getByRole('complementary', { name: 'Shopping assistant' });
  await expect(chat).toBeVisible();
  await expect(page.getByRole('button', { name: 'Ask the assistant' })).toHaveCount(0);
  await expect(chat.getByRole('button', { name: 'Close assistant' })).toHaveCount(0);
  const ask = async (text) => {
    await chat.getByLabel('Ask a shopping question').fill(text);
    await chat.getByRole('button', { name: 'Send question' }).click();
  };
  await ask('Compare the first two');
  await expect(page.getByRole('heading', { name: 'Compare products' })).toBeVisible();
  expect(new URL(page.url()).searchParams.getAll('id')).toEqual(firstTwo);
  await chat.getByRole('button', { name: 'Undo Compare' }).click();
  await expect(listings.nth(1)).toBeVisible();
  await ask('Show me the first one');
  await expect(chat.getByText('Here is the first listing we looked at.')).toBeVisible();
  await expect(chat.getByText(/Chosen by the assistant/)).toBeVisible();
  await expect(chat.getByText('The archive describes this listing.')).toBeVisible();
  await chat.getByText('Listing evidence', { exact: true }).click();
  await expect(chat.locator('details p')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cart (0)' })).toBeVisible();
});

test('phone layout keeps the assistant above the store without covering it', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(root);
  const chat = page.getByRole('complementary', { name: 'Shopping assistant' });
  await expect(chat.getByLabel('Ask a shopping question')).toBeVisible();
  const panel = await chat.boundingBox();
  const store = await page.getByRole('main').boundingBox();
  expect(panel.y + panel.height).toBeLessThanOrEqual(store.y);
});

test('desktop chat gives the conversation room and keeps the composer visible', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(root);
  const chat = page.getByRole('complementary', { name: 'Shopping assistant' });
  await expect(chat.getByLabel('Ask a shopping question')).toBeVisible();
  await expect(chat.getByText(/Scripted demo|Local shopping actions|ChatGPT listing search/)).toHaveCount(0);
  const panel = await chat.boundingBox();
  const turns = await chat.locator('.chat-turns').boundingBox();
  expect(panel.width).toBeGreaterThanOrEqual(400);
  expect(panel.height).toBeGreaterThanOrEqual(800);
  expect(turns.height).toBeGreaterThan(500);
});

test('conversational add asks for confirmation, changes the cart, and can be undone', async ({ page }) => {
  await page.goto(`${root}/?view=listing&product=B0B89ZSYS7`);
  await expect(page.getByRole('heading', { name: /Shure SM7B/ })).toBeVisible();
  const chat = page.getByRole('complementary', { name: 'Shopping assistant' });
  await chat.getByLabel('Ask a shopping question').fill('Put two of these in my basket');
  await chat.getByRole('button', { name: 'Send question' }).click();
  await expect(chat.getByText(/Shure SM7B.*Change quantity from 0 to 2/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cart (0)' })).toBeVisible();
  await chat.getByRole('button', { name: 'Confirm cart change' }).click();
  await expect(chat.getByText(/Cart updated:.*Quantity 2/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cart (2)' })).toBeVisible();
  await chat.getByRole('button', { name: 'Undo cart change' }).click();
  await expect(chat.getByText(/Undone:.*Quantity 0/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cart (0)' })).toBeVisible();
});

async function liveDock(page) {
  await page.route('**/api/catalog?summary=true', route => route.fulfill({
    json: { brands: [], shoppingChat: true, liveShopping: true },
  }));
  return page.getByRole('complementary', { name: 'Shopping assistant' });
}

async function send(chat, text) {
  await chat.getByLabel('Ask a shopping question').fill(text);
  await chat.getByRole('button', { name: 'Send question' }).click();
}

test('live dock sends without a browser consent checkbox', async ({ page }) => {
  const chat = await liveDock(page);
  let providerRequests = 0;
  await page.route('**/api/live-shopping-chat', async route => {
    expect(route.request().postDataJSON()).not.toHaveProperty('consent');
    providerRequests += 1;
    await route.fulfill({ json: { text: 'Answer', cards: [], sources: [], compare: null } });
  });
  await page.goto(`${root}/?view=listing&product=B0B89ZSYS7`);
  await expect(chat.getByLabel('Share this turn with ChatGPT')).toHaveCount(0);
  await send(chat, 'First question');
  await expect(chat.getByText('Answer')).toHaveCount(1);
  await send(chat, 'A follow-up question');
  await expect(chat.getByText('Answer')).toHaveCount(2);
  expect(providerRequests).toBe(2);
});

test('live dock sends the current page, shows saved cards in order, and opens exact Compare', async ({ page }) => {
  const chat = await liveDock(page);
  const ids = ['B0B89ZSYS7', 'B0C4CJND96'];
  await page.route('**/api/live-shopping-chat', async route => {
    const question = route.request().postDataJSON();
    if (question.text === 'Recommend something for me') {
      expect(question).toMatchObject({ view: 'listing', product: ids[0] });
      expect(question).not.toHaveProperty('consent');
      await route.fulfill({ json: { text: 'Saved recommendations', sources: [], compare: null,
        cards: ids.map((id, index) => ({ id, title: `Pick ${index + 1}`, category: 'Instruments', price: null,
          photo: null, reason: '', source_id: null, label: 'Recommended for you' })) } });
    } else {
      expect(question).toMatchObject({ text: 'Compare the first two', view: 'browse', q: 'Shure SM7B', page: 1 });
      await route.fulfill({ json: { text: 'Opening Compare', cards: [], sources: [], compare: ids } });
    }
  });
  await page.goto(`${root}/?view=listing&product=${ids[0]}`);
  await send(chat, 'Recommend something for me');
  await expect(chat.getByRole('button', { name: /Pick [12]/ })).toHaveText(['Pick 1', 'Pick 2']);
  await chat.getByRole('button', { name: 'Pick 2' }).click();
  await expect(page).toHaveURL(new RegExp(`view=listing&product=${ids[1]}`));
  await page.goto(`${root}/?view=browse&q=Shure+SM7B`);
  await send(chat, 'Compare the first two');
  await expect(page.getByRole('heading', { name: 'Compare products' })).toBeVisible();
  expect(new URL(page.url()).searchParams.getAll('id')).toEqual(ids);
  await chat.getByRole('button', { name: 'Undo Compare' }).click();
  await expect(page).toHaveURL(/view=browse&q=Shure\+SM7B/);
});

test('live dock discards delayed page answers and actions after returning to the same address', async ({ page }) => {
  const chat = await liveDock(page);
  const start = `${root}/?view=browse&q=Shure+SM7B`;
  await page.goto(start);
  for (const reply of [
    { compare: ['B0B89ZSYS7', 'B0C4CJND96'] },
    { compare: null, cartProposal: { token: 'unused', title: 'Stale', before: 0, after: 2 } },
    { compare: null, pageBound: true },
  ]) {
    let respond;
    const delayed = new Promise(resolve => { respond = resolve; });
    await page.route('**/api/live-shopping-chat', async route => {
      await delayed;
      await route.fulfill({ json: { text: 'Ready', cards: [], sources: [], ...reply } });
    }, { times: 1 });
    await send(chat, 'Use the current page');
    await expect(chat.getByRole('button', { name: 'Looking up…' })).toBeVisible();
    await page.getByRole('button', { name: 'Help me choose', exact: true }).first().click();
    await expect(page).toHaveURL(/view=needs/);
    await page.goBack();
    await expect(page).toHaveURL(start);
    respond();
    const pending = reply.pageBound ? 'answer' : 'action';
    await expect(chat.getByText(`The page changed before the ${pending} was ready.`, { exact: false }).last()).toBeVisible();
    await expect(chat.getByRole('button', { name: 'Send question' })).toBeVisible();
    await expect(page).toHaveURL(start);
    await expect(chat.getByRole('button', { name: 'Confirm cart change' })).toHaveCount(0);
  }
});

test('live dock uses the live confirmation and undo routes only after separate clicks', async ({ page }) => {
  const chat = await liveDock(page);
  const writes = [];
  await page.route('**/api/live-shopping-chat', route => route.fulfill({ json: {
    text: 'Review the exact cart change before confirming.', cards: [], sources: [], compare: null,
    cartProposal: { token: 'cart-proposal', title: 'Example guitar', before: 0, after: 2 },
  } }));
  await page.route('**/api/live-shopping-chat/cart/*', async route => {
    const action = new URL(route.request().url()).pathname.split('/').pop();
    writes.push([action, route.request().postDataJSON()]);
    await route.fulfill({ json: action === 'confirm' ? { before: 0, after: 2, undoToken: 'cart-receipt' } : { quantity: 0 } });
  });
  await page.goto(`${root}/?view=listing&product=B0B89ZSYS7`);
  await send(chat, 'Put two of these in my basket');
  await expect(chat.getByText('Change quantity from 0 to 2?')).toBeVisible();
  expect(writes).toEqual([]);
  await chat.getByRole('button', { name: 'Confirm cart change' }).click();
  await expect(chat.getByText(/Cart updated:.*Quantity 2/)).toBeVisible();
  await chat.getByRole('button', { name: 'Undo cart change' }).click();
  await expect(chat.getByText(/Undone:.*Quantity 0/)).toBeVisible();
  expect(writes).toEqual([['confirm', { token: 'cart-proposal' }], ['undo', { token: 'cart-receipt' }]]);
});

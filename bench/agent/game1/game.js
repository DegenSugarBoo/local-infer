/**
 * Cave Flyer - An original browser game
 * A round creature flies through a side-scrolling cave
 */

// Game constants
const GRAVITY = 0.8;
const FLAP_FORCE = -12;
const MAX_SPEED = 8;
const BASE_SPEED = 4;
const COLUMN_WIDTH = 60;
const COLUMN_GAP = 120;
const CANVAS_WIDTH = 800;
const CANVAS_HEIGHT = 600;

// Game state
let gameState = 'start'; // 'start', 'playing', 'gameover'
let score = 0;
let bestScore = 0;
let framesSinceLastDifficulty = 0;
let difficultyMultiplier = 1;

// Player
let player = {
    x: 0,
    y: CANVAS_HEIGHT / 2,
    radius: 20,
    velocityY: 0,
    grounded: false,
    isFlapping: false
};

// Columns
let columns = [];
let nextColumnX = CANVAS_WIDTH;

// Input
let keys = {
    Space: false,
    ArrowUp: false
};

// Canvas
const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d');

// DOM elements
const startScreen = document.getElementById('startScreen');
const gameOverScreen = document.getElementById('gameOverScreen');
const scoreDisplay = document.getElementById('score');
const finalScoreDisplay = document.getElementById('finalScore');
const bestScoreDisplay = document.getElementById('bestScore');
const startBtn = document.getElementById('startBtn');
const restartBtn = document.getElementById('restartBtn');

// Event listeners
startBtn.addEventListener('click', startGame);
restartBtn.addEventListener('click', startGame);
document.addEventListener('keydown', (e) => {
    if (e.code === 'Space') keys.Space = true;
    if (e.code === 'ArrowUp') keys.ArrowUp = true;
});
document.addEventListener('mousedown', () => {
    if (gameState === 'playing') {
        player.velocityY = FLAP_FORCE;
        player.isFlapping = true;
    }
});
document.addEventListener('touchstart', (e) => {
    if (e.touches.length > 0 && gameState === 'playing') {
        player.velocityY = FLAP_FORCE;
        player.isFlapping = true;
    }
});

// Load best score from localStorage
function loadBestScore() {
    const saved = localStorage.getItem('caveFlyerBestScore');
    if (saved) {
        bestScore = parseInt(saved, 10);
    }
}

// Save best score to localStorage
function saveBestScore() {
    if (score > bestScore) {
        bestScore = score;
        localStorage.setItem('caveFlyerBestScore', bestScore);
    }
}

// Start game
function startGame() {
    gameState = 'playing';
    score = 0;
    player.x = 0;
    player.y = CANVAS_HEIGHT / 2;
    player.velocityY = 0;
    player.grounded = false;
    player.isFlapping = false;
    columns = [];
    nextColumnX = CANVAS_WIDTH;
    framesSinceLastDifficulty = 0;
    difficultyMultiplier = 1;
    
    startScreen.style.display = 'none';
    gameOverScreen.style.display = 'none';
    scoreDisplay.textContent = score;
    
    requestAnimationFrame(gameLoop);
}

// Game loop
function gameLoop(timestamp) {
    if (gameState !== 'playing') return;
    
    const deltaTime = (timestamp - lastFrameTime) / 1000;
    lastFrameTime = timestamp;
    
    // Update player
    updatePlayer(deltaTime);
    
    // Update columns
    updateColumns(deltaTime);
    
    // Check collisions
    checkCollisions();
    
    // Update UI
    scoreDisplay.textContent = score;
    
    // Draw
    draw();
    
    requestAnimationFrame(gameLoop);
}

// Update player physics
function updatePlayer(deltaTime) {
    // Apply gravity
    player.velocityY += GRAVITY * deltaTime;
    
    // Apply flap force if flapping
    if (player.isFlapping) {
        player.velocityY = FLAP_FORCE;
        player.isFlapping = false;
    }
    
    // Apply horizontal movement
    player.x += (BASE_SPEED * difficultyMultiplier) * deltaTime;
    
    // Cap speed
    if (player.x > CANVAS_WIDTH - 100) {
        player.x = CANVAS_WIDTH - 100;
    }
    
    // Ground collision - ends the game
    if (player.y + player.radius >= CANVAS_HEIGHT - 50) {
        player.y = CANVAS_HEIGHT - 50 - player.radius;
        player.velocityY = 0;
        player.grounded = true;
        gameState = 'gameover';
        finalScoreDisplay.textContent = score;
        bestScoreDisplay.textContent = bestScore;
        gameOverScreen.style.display = 'flex';
        return;
    } else {
        player.grounded = false;
    }
}

// Update columns
function updateColumns(deltaTime) {
    // Move columns to the left
    columns.forEach(col => {
        col.x -= (BASE_SPEED * difficultyMultiplier) * deltaTime;
    });
    
    // Remove columns that have passed
    columns = columns.filter(col => col.x > -COLUMN_WIDTH);
    
    // Add new column if needed - fixed condition
    if (nextColumnX <= CANVAS_WIDTH - COLUMN_WIDTH) {
        columns.push({
            x: nextColumnX,
            y: Math.random() * (CANVAS_HEIGHT - 100) - 50, // Random height
            type: Math.random() < 0.5 ? 'stalactite' : 'stalagmite'
        });
        nextColumnX = CANVAS_WIDTH;
    }
}

// Check collisions
function checkCollisions() {
    // Check player vs columns
    for (const col of columns) {
        const colRect = {
            x: col.x,
            y: col.type === 'stalactite' ? col.y : col.y + CANVAS_HEIGHT - 50,
            width: COLUMN_WIDTH,
            height: col.type === 'stalactite' ? CANVAS_HEIGHT - col.y - 50 : 50
        };
        
        if (player.x < colRect.x + colRect.width &&
            player.x + player.radius > colRect.x &&
            player.y < colRect.y + colRect.height &&
            player.y + player.radius > colRect.y) {
            
            // Game over
            gameState = 'gameover';
            finalScoreDisplay.textContent = score;
            bestScoreDisplay.textContent = bestScore;
            gameOverScreen.style.display = 'flex';
            return;
        }
    }
    
    // Check if player has passed all columns
    if (player.x > CANVAS_WIDTH - 100) {
        score++;
        saveBestScore();
        
        // Increase difficulty every 5 points
        framesSinceLastDifficulty++;
        if (framesSinceLastDifficulty >= 5) {
            framesSinceLastDifficulty = 0;
            difficultyMultiplier += 0.1;
        }
    }
}

// Draw everything
function draw() {
    // Clear canvas
    ctx.fillStyle = '#1a1a2e';
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    
    // Draw gradient background (cave effect)
    const gradient = ctx.createLinearGradient(0, 0, 0, CANVAS_HEIGHT);
    gradient.addColorStop(0, '#2d2d4a');
    gradient.addColorStop(0.5, '#1a1a2e');
    gradient.addColorStop(1, '#0d0d1a');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    
    // Draw cave walls (left side)
    ctx.fillStyle = '#2d2d4a';
    ctx.fillRect(0, 0, 50, CANVAS_HEIGHT);
    
    // Draw stalactites and stalagmites
    columns.forEach(col => {
        const colX = col.x;
        const colY = col.y;
        const colHeight = col.type === 'stalactite' ? CANVAS_HEIGHT - colY - 50 : 50;
        
        // Draw column with gradient
        const columnGradient = ctx.createLinearGradient(colX, colY, colX, colY + colHeight);
        columnGradient.addColorStop(0, '#4a4a6a');
        columnGradient.addColorStop(0.5, '#6a6a8a');
        columnGradient.addColorStop(1, '#8a8aa8');
        ctx.fillStyle = columnGradient;
        ctx.fillRect(colX, colY, COLUMN_WIDTH, colHeight);
        
        // Add some texture/detail to columns
        ctx.fillStyle = '#3a3a5a';
        ctx.fillRect(colX + 5, colY + 10, COLUMN_WIDTH - 10, 10);
        ctx.fillRect(colX + 5, colY + colHeight - 10, COLUMN_WIDTH - 10, 10);
    });
    
    // Draw player
    drawPlayer();
    
    // Draw cave floor and ceiling decorations
    drawCaveDecorations();
}

// Draw player (round creature with eye)
function drawPlayer() {
    // Body - gradient circle
    const bodyGradient = ctx.createRadialGradient(
        player.x, player.y, player.radius * 0.3,
        player.x, player.y, player.radius
    );
    bodyGradient.addColorStop(0, '#6b8cff');
    bodyGradient.addColorStop(0.5, '#4a69ff');
    bodyGradient.addColorStop(1, '#2a4aff');
    
    ctx.fillStyle = bodyGradient;
    ctx.beginPath();
    ctx.arc(player.x, player.y, player.radius, 0, Math.PI * 2);
    ctx.fill();
    
    // Eye - white circle
    ctx.fillStyle = 'white';
    ctx.beginPath();
    ctx.arc(player.x - 8, player.y - 4, 6, 0, Math.PI * 2);
    ctx.fill();
    
    // Eye pupil - black circle
    ctx.fillStyle = 'black';
    ctx.beginPath();
    ctx.arc(player.x - 6, player.y - 4, 2, 0, Math.PI * 2);
    ctx.fill();
    
    // Eye highlight
    ctx.fillStyle = 'white';
    ctx.beginPath();
    ctx.arc(player.x - 5, player.y - 5, 1, 0, Math.PI * 2);
    ctx.fill();
    
    // Small wings (optional decoration)
    ctx.fillStyle = '#4a69ff';
    ctx.beginPath();
    ctx.moveTo(player.x - 15, player.y);
    ctx.lineTo(player.x - 20, player.y + 8);
    ctx.lineTo(player.x - 15, player.y + 16);
    ctx.fill();
    
    ctx.beginPath();
    ctx.moveTo(player.x + 15, player.y);
    ctx.lineTo(player.x + 20, player.y + 8);
    ctx.lineTo(player.x + 15, player.y + 16);
    ctx.fill();
}

// Draw cave decorations
function drawCaveDecorations() {
    // Draw some floating particles/debris
    for (let i = 0; i < 10; i++) {
        const x = Math.random() * CANVAS_WIDTH;
        const y = Math.random() * CANVAS_HEIGHT;
        const size = Math.random() * 3 + 1;
        
        ctx.fillStyle = `rgba(100, 150, 200, ${Math.random() * 0.5 + 0.2})`;
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
    }
    
    // Draw some cave stalactites on the ceiling
    for (let i = 0; i < 5; i++) {
        const x = Math.random() * (CANVAS_WIDTH - 100);
        const y = 50;
        const size = Math.random() * 10 + 5;
        
        ctx.fillStyle = '#4a4a6a';
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
    }
}

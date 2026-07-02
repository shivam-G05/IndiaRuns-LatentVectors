const express = require('express');
require('dotenv').config();
const cors = require('cors');
const routes = require('./routes/routes');

const app = express();

app.use(express.json({ limit: '2mb' }));

app.use(cors({
    origin : "https://indiaruns-latentvectors.onrender.com"
}));

app.get('/', (req, res) => {
    res.status(200).json({ message: 'IndiaRuns backend is running' });
});

app.use('/api', routes);

module.exports = app;

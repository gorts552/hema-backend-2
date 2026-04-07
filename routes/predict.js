const express = require('express');
const axios = require('axios');

const router = express.Router();

// FastAPI base URL (adjust port if needed)
const FASTAPI_URL = 'http://localhost:8000/predict-risk';

// POST /api/predict-risk
router.post('/', async (req, res) => {
  try {
    const inputData = req.body; // JSON sent from Flutter

    // Call FastAPI
    const response = await axios.post(FASTAPI_URL, inputData, {
      timeout: 15000, // 15s timeout to prevent 504
    });

    res.json(response.data); // Return ML result to frontend
  } catch (error) {
    console.error('Error calling FastAPI:', error.message);

    // Return structured error
    if (error.response) {
      // FastAPI returned an error
      res.status(error.response.status).json(error.response.data);
    } else if (error.code === 'ECONNABORTED') {
      res.status(504).json({ error: 'FastAPI request timed out' });
    } else {
      res.status(500).json({ error: error.message });
    }
  }
});

module.exports = router;

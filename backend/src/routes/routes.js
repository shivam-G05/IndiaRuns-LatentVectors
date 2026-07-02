const express = require('express');
const controller = require('../controllers/controller');

const router = express.Router();

router.get('/shortlist', controller.getShortlist);
router.get('/candidates/:id', controller.getCandidate);
router.get('/jd', controller.getJD);
router.get('/stats', controller.getStats);
router.post('/rank', controller.rerank);
router.post('/candidates/:id/explain', controller.explainCandidate);

module.exports = router;

// Point-to-Point Matching Visualization
class MatchingVisualizer {
    constructor() {
        this.currentMatches = [];
        this.displayMode = 'top50';
        this.visualizationMode = 'lines';
        this.confidenceThreshold = 0.5;
        this.selectedPoint = null;
        this.queryPath = null;
        this.resultPath = null;
    }

    showMatching(queryPath, resultPath) {
        this.queryPath = queryPath;
        this.resultPath = resultPath;
        
        // Show loading modal
        this.showLoadingModal();
        
        // Fetch matching data
        fetch('/match', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                query_path: queryPath,
                result_path: resultPath,
                conf_threshold: this.confidenceThreshold
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                this.currentMatches = data.matches;
                this.statistics = data.statistics;
                this.imageSizes = data.image_sizes;
                this.visualizations = data.visualizations;
                this.renderMatchingModal(data);
            } else {
                alert('Error: ' + data.error);
                this.closeModal();
            }
        })
        .catch(error => {
            alert('Error matching images: ' + error);
            this.closeModal();
        });
    }

    showLoadingModal() {
        const modal = document.getElementById('matchingModal');
        modal.style.display = 'block';
        modal.innerHTML = `
            <div class="modal-content-large">
                <div class="loading-spinner">
                    <div class="spinner"></div>
                    <p>Computing point-to-point matches...</p>
                </div>
            </div>
        `;
    }

    renderMatchingModal(data) {
        const modal = document.getElementById('matchingModal');
        const matches = this.displayMode === 'top50' ? data.top_50 : data.matches;
        
        modal.innerHTML = `
            <div class="modal-content-large">
                <span class="close-modal" onclick="matchingViz.closeModal()">&times;</span>
                
                <h2>Point-to-Point Matching Results</h2>
                
                <!-- Statistics -->
                <div class="match-stats">
                    <div class="stat-item">
                        <span class="stat-label">Total Matches:</span>
                        <span class="stat-value">${data.statistics.total}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">High Confidence:</span>
                        <span class="stat-value high">${data.statistics.high_conf}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Medium Confidence:</span>
                        <span class="stat-value medium">${data.statistics.medium_conf}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Low Confidence:</span>
                        <span class="stat-value low">${data.statistics.low_conf}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Avg Confidence:</span>
                        <span class="stat-value">${(data.statistics.avg_confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Coverage:</span>
                        <span class="stat-value">${data.statistics.coverage.toFixed(1)}%</span>
                    </div>
                </div>
                
                <!-- Controls -->
                <div class="match-controls">
                    <div class="control-group">
                        <label>Display Mode:</label>
                        <button class="${this.displayMode === 'top50' ? 'active' : ''}" 
                                onclick="matchingViz.setDisplayMode('top50')">
                            Top 50 (${data.top_50.length})
                        </button>
                        <button class="${this.displayMode === 'all' ? 'active' : ''}" 
                                onclick="matchingViz.setDisplayMode('all')">
                            All Matches (${data.matches.length})
                        </button>
                    </div>
                    
                    <div class="control-group">
                        <label>Visualization:</label>
                        <button class="${this.visualizationMode === 'lines' ? 'active' : ''}" 
                                onclick="matchingViz.setVisualizationMode('lines')">
                            Lines
                        </button>
                        <button class="${this.visualizationMode === 'points' ? 'active' : ''}" 
                                onclick="matchingViz.setVisualizationMode('points')">
                            Points
                        </button>
                        <button class="${this.visualizationMode === 'both' ? 'active' : ''}" 
                                onclick="matchingViz.setVisualizationMode('both')">
                            Both
                        </button>
                        <button class="${this.visualizationMode === 'heatmap' ? 'active' : ''}" 
                                onclick="matchingViz.setVisualizationMode('heatmap')">
                            Heatmap
                        </button>
                    </div>
                    
                    <div class="control-group">
                        <label>Confidence Threshold: ${this.confidenceThreshold.toFixed(2)}</label>
                        <input type="range" min="0.2" max="1" step="0.05" 
                               value="${this.confidenceThreshold}" 
                               oninput="matchingViz.setConfidenceThreshold(this.value)">
                        <span style="font-size: 0.85em; color: #666;">(Higher = Better Quality)</span>
                    </div>
                </div>
                
                <!-- Visualization Area -->
                <div id="visualizationArea" class="visualization-area">
                    ${this.renderVisualization(data)}
                </div>
                
                <!-- Interactive Canvas -->
                <div id="interactiveCanvas" class="interactive-canvas">
                    <canvas id="matchCanvas"></canvas>
                </div>
            </div>
        `;
        
        this.setupInteractiveCanvas(data);
    }

    renderVisualization(data) {
        if (this.visualizationMode === 'heatmap') {
            return `
                <div class="heatmap-container">
                    <div class="heatmap-image">
                        <h3>Query Image Heatmap</h3>
                        <img src="${this.visualizations.heatmap_query}" alt="Query Heatmap">
                    </div>
                    <div class="heatmap-image">
                        <h3>Result Image Heatmap</h3>
                        <img src="${this.visualizations.heatmap_result}" alt="Result Heatmap">
                    </div>
                </div>
            `;
        } else {
            const vizKey = this.visualizationMode === 'both' ? 'both' : 
                          this.visualizationMode === 'points' ? 'points' : 'lines';
            return `
                <div class="side-by-side-container">
                    <img src="${this.visualizations[vizKey]}" alt="Matching Visualization">
                    <p class="viz-hint">Click on image to highlight specific matches</p>
                </div>
            `;
        }
    }

    setupInteractiveCanvas(data) {
        // This would set up interactive canvas for click-to-highlight
        // For now, we'll use the pre-rendered visualizations
    }

    setDisplayMode(mode) {
        this.displayMode = mode;
        this.showMatching(this.queryPath, this.resultPath);
    }

    setVisualizationMode(mode) {
        this.visualizationMode = mode;
        document.getElementById('visualizationArea').innerHTML = this.renderVisualization({
            visualizations: this.visualizations
        });
    }

    setConfidenceThreshold(value) {
        this.confidenceThreshold = parseFloat(value);
        document.querySelector('.control-group label').textContent = 
            `Confidence Threshold: ${this.confidenceThreshold.toFixed(2)}`;
        
        // Recompute matches with new threshold
        this.showMatching(this.queryPath, this.resultPath);
    }

    closeModal() {
        document.getElementById('matchingModal').style.display = 'none';
    }
}

// Global instance
const matchingViz = new MatchingVisualizer();

// Close modal when clicking outside
window.onclick = function(event) {
    const modal = document.getElementById('matchingModal');
    if (event.target == modal) {
        matchingViz.closeModal();
    }
}

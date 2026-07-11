async function analyzeEmail() {
    const email = document.getElementById("emailInput").value.trim();
    if (!email) {
        alert("Please enter some email content to run the analysis.");
        return;
    }
    const runBtn = document.getElementById("runBtn");
    
    // Save original button layout and set loading state
    const originalBtnHtml = runBtn.innerHTML;
    runBtn.disabled = true;
    runBtn.innerHTML = '<span class="spinner"></span> Running...';

    try {
        const response = await fetch("http://127.0.0.1:5000/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                email: email
            })
        });

        const data = await response.json();

        // Update textual scores
        document.getElementById("finalScore").textContent = data.final_score;
        document.getElementById("heuristicScore").textContent = data.heuristic_score;
        document.getElementById("urlScore").textContent = data.url_score;
        document.getElementById("llmScore").textContent = data.llm_score;

        // Update risk slider pin location
        const score = Math.max(0, Math.min(100, data.final_score));
        document.getElementById("sliderPin").style.left = `${score}%`;

        // Update risk level badge text and styling
        const badge = document.getElementById("riskLevelBadge");
        badge.className = ""; // clear old classes
        if (score < 30) {
            badge.textContent = "Safe";
            badge.classList.add("badge-safe");
        } else if (score < 70) {
            badge.textContent = "Suspicious";
            badge.classList.add("badge-warning");
        } else {
            badge.textContent = "High Danger";
            badge.classList.add("badge-danger");
        }

        // Format LLM explanation into bullet points
        const rawExplanation = data.llm_analysis || "";
        const sentences = rawExplanation
            .split(". ")
            .map(sentence => sentence.trim())
            .filter(sentence => sentence.length > 0);

        const formatted = sentences
            .map(sentence => {
                const dot = sentence.endsWith(".") ? "" : ".";
                return `<li>${sentence}${dot}</li>`;
            })
            .join("");

        document.getElementById("llmAnalysis").innerHTML = `<ul>${formatted}</ul>`;

        // Show the results panel
        document.getElementById("result").classList.remove("hidden");
    } catch (error) {
        console.error("Analysis request failed:", error);
        alert("Failed to analyze email. Please check that your backend server is running.");
    } finally {
        // Restore button state
        runBtn.disabled = false;
        runBtn.innerHTML = originalBtnHtml;
    }
}

document.getElementById("year").textContent = new Date().getFullYear();
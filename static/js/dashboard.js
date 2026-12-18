// static/js/dashboard.js

function secureFetch(input, init = {}) {
    const headers = new Headers(init.headers || {});
    const method = (init.method || "GET").toUpperCase();
    if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
        const token = document.querySelector('meta[name="csrf-token"]')?.content;
        if (token) headers.set("X-CSRF-Token", token);
    }
    return fetch(input, { ...init, headers });
}

// Active Scanner camera control
let streamActive = false;

function toggleCamera(action) {
    const videoFeed = document.getElementById("video-feed");
    const camStatus = document.getElementById("camera-status");
    
    if (action === "start") {
        if (!streamActive) {
            videoFeed.src = "/video_feed";
            videoFeed.style.display = "block";
            camStatus.textContent = "Feed: Active";
            streamActive = true;
        }
    } else {
        if (streamActive) {
            videoFeed.src = "";
            videoFeed.style.display = "none";
            camStatus.textContent = "Feed: Off";
            streamActive = false;
            // Call server to release camera resource
            secureFetch("/stop_camera", { method: "POST" });
        }
    }
}

// Voice Check-in trigger
function triggerVoiceCheckin() {
    const statusText = document.getElementById("voice-status");
    const outputConsole = document.getElementById("console-output");
    
    statusText.textContent = "🎙️ Listening... Speak your ID now!";
    statusText.style.color = "#F59E0B"; // Yellow warning
    
    appendConsoleLog("System: Starting microphone check-in session (3 seconds)...");
    
    secureFetch("/voice_feed", { method: "POST" })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                statusText.textContent = "✓ Check-in Success!";
                statusText.style.color = "#10B981"; // Success Green
                appendConsoleLog(`Success: ${data.message}`);
                // Refresh statistics
                refreshStats();
            } else {
                statusText.textContent = "✗ Verification Failed";
                statusText.style.color = "#EF4444"; // Danger Red
                appendConsoleLog(`Error: ${data.message}`);
            }
        })
        .catch(error => {
            console.error("Voice check-in error:", error);
            statusText.textContent = "✗ Network Error";
            statusText.style.color = "#EF4444";
            appendConsoleLog("Error: Network failure calling voice check-in.");
        });
}

// Voice Enrollment Sample trigger
function triggerVoiceEnroll(sampleNum) {
    const studentId = document.getElementById("enroll-id").value;
    const btn = document.getElementById(`btn-sample-${sampleNum}`);
    const status = document.getElementById(`status-sample-${sampleNum}`);
    
    if (!studentId) {
        alert("Please set the Student ID first before recording voice samples!");
        return;
    }
    
    status.textContent = "🎙️ Recording...";
    status.style.color = "#F59E0B";
    
    secureFetch("/voice_enroll_sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId, sample_num: sampleNum })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            status.textContent = "✓ Recorded";
            status.style.color = "#10B981";
            btn.classList.add("btn-secondary");
            btn.classList.remove("btn-primary");
            
            // Check if all 3 are done
            checkVoiceEnrollComplete(studentId);
        } else {
            status.textContent = "✗ Failed";
            status.style.color = "#EF4444";
        }
    })
    .catch(err => {
        console.error(err);
        status.textContent = "✗ Error";
        status.style.color = "#EF4444";
    });
}

function checkVoiceEnrollComplete(studentId) {
    const s1 = document.getElementById("status-sample-1").textContent;
    const s2 = document.getElementById("status-sample-2").textContent;
    const s3 = document.getElementById("status-sample-3").textContent;
    const finalStatus = document.getElementById("voice-enroll-final-status");
    
    if (s1.includes("✓") && s2.includes("✓") && s3.includes("✓")) {
        finalStatus.textContent = "Processing and averaging voiceprint...";
        finalStatus.style.color = "#F59E0B";
        
        secureFetch("/voice_enroll_compile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ student_id: studentId })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                finalStatus.textContent = "✓ Voice Profile successfully enrolled!";
                finalStatus.style.color = "#10B981";
            } else {
                finalStatus.textContent = "✗ Error: " + data.message;
                finalStatus.style.color = "#EF4444";
            }
        });
    }
}

// RFID card simulation trigger
function triggerRFIDScan() {
    const rfidInput = document.getElementById("rfid-input-val");
    const tag = rfidInput.value.trim();
    const action = document.getElementById("rfid-action").value;
    
    if (!tag) {
        alert("Please enter a card tag number to scan.");
        return;
    }
    
    appendConsoleLog(`System: RFID ${action} for card [Tag: ${tag}]...`);
    
    secureFetch("/rfid_feed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rfid_tag: tag, action })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            appendConsoleLog(`Success: ${data.message}`);
            rfidInput.value = ""; // Clear input
            refreshStats();
        } else {
            appendConsoleLog(`Error: ${data.message}`);
        }
    })
    .catch(err => {
        console.error(err);
        appendConsoleLog("Error: RFID network failure.");
    });
}

// Roster directory operations
function selectStudentProfile(studentId) {
    // Highlight card
    document.querySelectorAll(".student-card").forEach(c => c.classList.remove("active"));
    const selectedCard = document.getElementById(`card-${studentId}`);
    if (selectedCard) selectedCard.classList.add("active");
    
    // Load student data details
    secureFetch(`/student_profile_details/${encodeURIComponent(studentId)}`)
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                // Show profile panels
                document.getElementById("no-profile-selected").style.display = "none";
                document.getElementById("profile-detail-card").style.display = "block";
                
                // Set images & names
                document.getElementById("p-avatar").textContent = data.student.name.charAt(0);
                document.getElementById("p-name").textContent = data.student.name;
                document.getElementById("p-id").textContent = "ID: " + data.student.student_id;
                document.getElementById("p-dept").textContent = "Department: " + data.student.department;
                document.getElementById("p-enroll-date").textContent = "Enrolled: " + data.student.enroll_date;
                
                // Set voice & RFID labels
                const vStatus = document.getElementById("p-voice-status");
                if (data.student.voice_enrolled) {
                    vStatus.textContent = "✓ Voiceprint Enrolled";
                    vStatus.className = "badge badge-present";
                } else {
                    vStatus.textContent = "✗ No Voice Enrolled";
                    vStatus.className = "badge badge-absent";
                }
                
                const rStatus = document.getElementById("p-rfid-status");
                if (data.student.rfid_tag) {
                    rStatus.textContent = `✓ Card Linked: ${data.student.rfid_tag}`;
                    rStatus.className = "badge badge-present";
                } else {
                    rStatus.textContent = "✗ No RFID Tag Linked";
                    rStatus.className = "badge badge-absent";
                }
                
                // Show statistics
                const rate = data.stats.attendance_rate;
                document.getElementById("p-rate-percent").textContent = `${rate.toFixed(1)}%`;
                
                const prog = document.getElementById("p-progress-bar");
                prog.style.width = `${rate}%`;
                
                // Color codes
                if (rate >= 80) prog.style.backgroundColor = "#10B981";
                else if (rate >= 65) prog.style.backgroundColor = "#F59E0B";
                else prog.style.backgroundColor = "#EF4444";
                
                document.getElementById("p-summary-text").textContent = 
                    `Checked in for ${data.stats.attended_days} out of ${data.stats.total_days} active school days.`;
                
                // Load logs timeline
                const historyBox = document.getElementById("p-history-timeline");
                historyBox.innerHTML = "";
                if (data.stats.history.length > 0) {
                    data.stats.history.forEach(h => {
                        const item = document.createElement("div");
                        item.className = "log-item";
                        item.style.padding = "6px 0";
                        item.style.borderBottom = "1px solid rgba(255,255,255,0.03)";
                        const statusClass = {
                            Present: "badge-present",
                            Late: "badge-late",
                            Absent: "badge-absent"
                        }[h.status] || "badge-absent";
                        item.textContent = `${h.status === "Absent" ? "✗" : "✓"} ${h.date} - In: ${h.check_in || "—"}${h.check_out ? ` | Out: ${h.check_out}` : ""} [${h.method}] `;
                        const badge = document.createElement("span");
                        badge.className = `badge ${statusClass}`;
                        badge.textContent = h.status;
                        item.appendChild(badge);
                        historyBox.appendChild(item);
                    });
                } else {
                    historyBox.innerHTML = "<p style='color: var(--text-muted); font-style: italic;'>No attendance logged yet.</p>";
                }
                
                // Save active reference for forms
                document.getElementById("override-student-id").value = data.student.student_id;
                document.getElementById("link-rfid-student-id").value = data.student.student_id;
                
            } else {
                alert("Failed to load profile details.");
            }
        });
}

// Manual Attendance Override AJAX
function submitManualOverride() {
    const studentId = document.getElementById("override-student-id").value;
    const date = document.getElementById("override-date").value;
    const status = document.getElementById("override-status").value;
    
    if (!studentId) return;
    
    secureFetch("/manual_override", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId, date: date, status: status })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            alert(data.message);
            // Refresh detailed profile
            selectStudentProfile(studentId);
        } else {
            alert("Error: " + data.message);
        }
    });
}

// Link RFID Tag card AJAX
function submitLinkRFID() {
    const studentId = document.getElementById("link-rfid-student-id").value;
    const tag = document.getElementById("link-rfid-tag").value.trim();
    
    if (!studentId) return;
    
    secureFetch("/link_rfid", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId, rfid_tag: tag })
    })
    .then(response => response.json())
    .then(data => {
        alert(data.message);
        if (data.success) {
            closeModal("rfid-modal");
            selectStudentProfile(studentId);
        }
    });
}

// Delete student biometrics permanently
function deleteActiveStudent() {
    const studentId = document.getElementById("override-student-id").value;
    if (!studentId) return;
    
    if (confirm(`Are you sure you want to permanently delete student profile ${studentId}?\nThis will erase all facial embeddings, voice prints, and attendance records.`)) {
        secureFetch(`/delete_student/${encodeURIComponent(studentId)}`, { method: "POST" })
            .then(response => response.json())
            .then(data => {
                alert(data.message);
                if (data.success) {
                    location.reload();
                }
            });
    }
}

// Helper: refresh stats panel in scanner view
function refreshStats() {
    secureFetch("/dashboard_stats_json")
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                const enrolled = document.getElementById("total-enrolled-lbl");
                const present = document.getElementById("present-today-lbl");
                if (enrolled) enrolled.textContent = data.stats.total_enrolled;
                if (present) present.textContent = data.stats.present_today;
            }
        });
}

// Helper: write messages to scanner output console
function appendConsoleLog(message) {
    const consoleBox = document.getElementById("console-output");
    if (!consoleBox) return;
    
    const time = new Date().toLocaleTimeString();
    consoleBox.textContent += `[${time}] ${message}\n`;
    consoleBox.scrollTop = consoleBox.scrollHeight;
}

// Modal helper controls
function openModal(modalId) {
    const m = document.getElementById(modalId);
    if (m) m.classList.add("open");
}

function closeModal(modalId) {
    const m = document.getElementById(modalId);
    if (m) m.classList.remove("open");
}

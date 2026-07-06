import { Component, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ChatService } from './chat.service';

interface Message {
  role: 'user' | 'assistant';
  text: string;
}

@Component({
  selector: 'app-root',
  imports: [FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  protected readonly title = signal('Pharmacy RAG Assistant');
  protected readonly messages = signal<Message[]>([]);
  protected readonly question = signal('');
  protected readonly loading = signal(false);
  protected readonly error = signal<string | null>(null);

  constructor(private chat: ChatService) {}

  send(): void {
    const text = this.question().trim();
    if (!text || this.loading()) {
      return;
    }

    this.messages.update((msgs) => [...msgs, { role: 'user', text }]);
    this.question.set('');
    this.loading.set(true);
    this.error.set(null);

    this.chat.ask(text).subscribe({
      next: (res) => {
        this.messages.update((msgs) => [...msgs, { role: 'assistant', text: res.answer }]);
        this.loading.set(false);
      },
      error: (err) => {
        this.error.set(
          'Could not reach the agent API at http://localhost:8000 — is `uvicorn api:app --reload --port 8000` running?'
        );
        this.loading.set(false);
        console.error(err);
      },
    });
  }
}
